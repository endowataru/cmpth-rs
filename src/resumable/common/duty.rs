//! The standard [`DutyService`]: duties in a [`DutyRegistry`], run by idle
//! workers and a keeper thread.
//!
//! A duty becomes runnable at the time its last poll (or a request) named.
//! From then on it is run, cheapest first, by:
//!
//! 1. a worker that loses nothing by it: an idle worker, at the points
//!    where its idle policy already does something slow (yields its
//!    thread, or goes to sleep), or a task's `yield_now`; the duties ready
//!    there run in order of value, the parties blocked on each
//!    ([`DutyBase::num_blocked`](crate::traits::DutyBase::num_blocked) and [`DutyWaitHint::set_num_blocked_hint`]) per
//!    nanosecond of its measured cost;
//! 2. the keeper, a thread that runs a ready duty once the parties blocked
//!    on it, times the time it has been ready, exceed its cost plus the
//!    keeper's ([`DutyOptions::keeper_cost`]), or, with no one blocked,
//!    after [`DutyOptions::idle_cap`].  It sleeps until then, except while
//!    some duty reports parties blocked on it ([`DutyBase::num_blocked`](crate::traits::DutyBase::num_blocked)): then it
//!    stays awake, yielding its CPU, since a sleep's timer is far coarser
//!    than those delays.
//!
//! A duty that reports [`DutyBase::num_blocked`](crate::traits::DutyBase::num_blocked) is ready from its last run on
//! while that is above 0.
//!
//! A [`SyncWaitingDuty`], whose run may wait, only runs on the keeper:
//! outside the registry's lock, so the workers keep running the other
//! duties meanwhile, as soon as it is ready.  An [`AsyncWaitingDuty`]'s
//! run is a future whose segments run like any other duty's runs, by
//! whoever finds it ready; while its run is suspended, it is ready only
//! once its waker fires.
//!
//! Busy workers never check, and neither does a worker between two tasks
//! (fork-join code hits the idle loop between tasks): the scheduler's paths
//! are unchanged up to the policy's yield, where a process without duties
//! pays one relaxed load.
//!
//! No duty runs under the registry's lock, which only guards the list: a
//! runner picks the ready duties under it, then claims and runs them one
//! at a time without it.  So a run may register, request and drop duties
//! (its own too), and a slow one delays nobody but its runner.  The claim
//! (one atomic word per duty) keeps one duty's runs from overlapping, and a
//! drop waits for a run in progress, so a dropped duty never runs again.
//! A duty that panics runs no more; the others go on.
//!
//! Times inside are nanoseconds since the first use; a [`RegistryClock`]
//! converts its own times to that scale.
//!
//! Every [`DutyDomain`] is a [`DutyService`]: it registers duties in its
//! registry, and the idle workers of a system whose `Duties` it is serve
//! that registry.  [`GlobalDuties`] (the default) uses the process-wide
//! one, a domain of one's own a `static` registry, and [`NoDuties`] the
//! process-wide one without serving it.

use std::cell::{Cell, UnsafeCell};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::future::Future;
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use crate::traits::{AsyncWaitingDuty, Duty, DutyClock, DutyJob, DutyTaskHost, DutyHandleLike, DutyRequesterLike, DutyService, DutyStats, DutyWaitHint, SyncWaitingDuty, TimeOf};

/// "Never" as a time.
const NEVER: u64 = u64::MAX;

/// A clock a [`DutyRegistry`] can keep times of: its times convert to and
/// from the registry's nanoseconds.
pub trait RegistryClock: DutyClock {
    fn to_ns(t: Self::Time) -> u64;
    fn from_ns(n: u64) -> Self::Time;
}

/// The std monotonic clock ([`Instant`]).
pub struct StdClock;

impl DutyClock for StdClock {
    type Time = Instant;

    #[inline]
    fn now() -> Instant {
        Instant::now()
    }
}

impl RegistryClock for StdClock {
    fn to_ns(t: Instant) -> u64 {
        ns(t.saturating_duration_since(epoch()))
    }

    fn from_ns(n: u64) -> Instant {
        epoch() + Duration::from_nanos(n.min(NEVER / 2))
    }
}

/// A duty's work on the registry's nanoseconds.
trait Work: Send + Sync {
    /// One run (or, for a future, one segment of it).  Called only by the
    /// runner that claimed the duty.
    fn step(&self, now: u64, cx: &mut Context<'_>) -> Poll<Option<u64>>;
    fn num_blocked(&self) -> u32;
}

/// A [`Duty`] or [`SyncWaitingDuty`] on clock `C`.
struct RunWork<C, D>(D, PhantomData<fn() -> C>);

impl<C: RegistryClock, D: Duty<Time = C::Time>> Work for RunWork<C, Plain<D>> {
    fn step(&self, now: u64, _cx: &mut Context<'_>) -> Poll<Option<u64>> {
        Poll::Ready(self.0.0.run(C::from_ns(now)).map(C::to_ns))
    }

    #[inline]
    fn num_blocked(&self) -> u32 {
        self.0.0.num_blocked()
    }
}

impl<C: RegistryClock, D: SyncWaitingDuty<Time = C::Time>> Work for RunWork<C, Waiting<D>> {
    fn step(&self, now: u64, _cx: &mut Context<'_>) -> Poll<Option<u64>> {
        Poll::Ready(self.0.0.run(C::from_ns(now)).map(C::to_ns))
    }

    #[inline]
    fn num_blocked(&self) -> u32 {
        self.0.0.num_blocked()
    }
}

struct Plain<D>(D);
struct Waiting<D>(D);

type RunFuture = Pin<Box<dyn Future<Output = Option<u64>> + Send>>;

/// An [`AsyncWaitingDuty`] on clock `C`, with its run in progress.
struct AsyncWork<C, D> {
    duty: Arc<D>,
    fut: UnsafeCell<Option<RunFuture>>,
    _c: PhantomData<fn() -> C>,
}

// SAFETY: `fut` is only touched by the runner that claimed the duty.
unsafe impl<C, D: Send + Sync> Sync for AsyncWork<C, D> {}

impl<C: RegistryClock, D: AsyncWaitingDuty<Time = C::Time>> Work for AsyncWork<C, D> {
    fn step(&self, now: u64, cx: &mut Context<'_>) -> Poll<Option<u64>> {
        // SAFETY: the duty is claimed, so never two at once.
        let slot = unsafe { &mut *self.fut.get() };
        let fut = slot.get_or_insert_with(|| {
            let f = Arc::clone(&self.duty).run(C::from_ns(now));
            Box::pin(async move { f.await.map(C::to_ns) })
        });
        let r = fut.as_mut().poll(cx);
        if r.is_ready() {
            *slot = None;
        }
        r
    }

    #[inline]
    fn num_blocked(&self) -> u32 {
        self.duty.num_blocked()
    }
}

/// Wakes an [`AsyncWaitingDuty`]'s run: makes the duty ready now.
struct DutyWaker(std::sync::Weak<Inner>);

impl std::task::Wake for DutyWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        if let Some(i) = self.0.upgrade() {
            i.request(now_ns());
        }
    }
}

/// A runner has claimed the duty: it runs, or is about to.
const RUNNING: u8 = 1;
/// Someone planned without the duty because it was [`RUNNING`]: its
/// runner replans it when it is done.
const MISSED: u8 = 2;
/// Dropped, or its run panicked: never runs again.
const DEAD: u8 = 4;

struct Inner {
    home: &'static DutyRegistry,
    work: Box<dyn Work>,
    /// Whether `work` reports who is blocked on it
    /// ([`DutyBase::HAS_NUM_BLOCKED`]).
    pulls: bool,
    /// Its run may wait ([`SyncWaitingDuty`]): it needs a stack of its own.
    waits: bool,
    /// [`RUNNING`], [`MISSED`] and [`DEAD`].
    state: AtomicU8,
    /// Where its runs get a stack of their own.
    host: Option<Box<dyn DutyTaskHost>>,
    /// An [`AsyncWaitingDuty`]'s run is suspended: it becomes runnable
    /// only when its waker fires (or as requested).
    pending: AtomicBool,
    /// The waker of an [`AsyncWaitingDuty`]'s run.
    waker: Option<Waker>,
    /// When it becomes runnable; `NEVER` if not planned.
    ready: AtomicU64,
    /// When its last poll ended.
    last: AtomicU64,
    /// Parties that may be blocked on it once it is due
    /// ([`DutyWaitHint::set_num_blocked_hint`]).
    hint: AtomicU32,
    /// Moving average of a poll's cost, nanoseconds.
    cost: AtomicU64,
    keeper_polls: AtomicU64,
    worker_polls: AtomicU64,
}

impl Inner {
    /// Parties it reports blocked on it ([`DutyBase::num_blocked`](crate::traits::DutyBase::num_blocked)).
    /// If that panics, the duty is dead, as if its run had: the caller may
    /// hold the registry's lock, or be the keeper.
    fn pulled(&self) -> u32 {
        if !self.pulls || self.state.load(Ordering::Relaxed) & DEAD != 0 {
            return 0;
        }
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.work.num_blocked())).unwrap_or_else(|_| {
            self.state.fetch_or(DEAD, Ordering::Relaxed);
            0
        })
    }

    /// Parties blocked until it runs.
    fn blocked(&self) -> u64 {
        u64::from(self.hint.load(Ordering::Relaxed)) + u64::from(self.pulled())
    }

    /// When it became runnable: as planned, or since its last run while
    /// it reports parties blocked on it (but a suspended future's run
    /// waits for its waker).
    fn ready(&self) -> u64 {
        let ready = self.ready.load(Ordering::Relaxed);
        if self.pulled() != 0 && !self.pending.load(Ordering::Relaxed) { ready.min(self.last.load(Ordering::Relaxed)) } else { ready }
    }

    /// Take the right to run it, unless someone has it or it is dead.
    fn claim(&self) -> bool {
        let old = self.state.fetch_or(RUNNING, Ordering::AcqRel);
        if old & (RUNNING | DEAD) == DEAD {
            self.state.fetch_and(!RUNNING, Ordering::Release);
        }
        old & (RUNNING | DEAD) == 0
    }

    /// Give the claim back.  The next plan is worked out before: once the
    /// claim is gone, the duty may be dropped, and none of its code runs
    /// after that.
    fn release(&self) {
        let mut missed = false;
        loop {
            let ready = self.ready();
            let due = if !missed { NEVER } else if self.waits { ready } else { self.due_time() };
            match self.state.compare_exchange(RUNNING, 0, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    self.home.lower_half_due(ready);
                    self.home.wake_keeper_by(due);
                    return;
                }
                Err(s) if s & DEAD != 0 => {
                    self.state.fetch_and(!(RUNNING | MISSED), Ordering::Release);
                    return;
                }
                // Someone planned without it: with what they left, again.
                Err(_) => {
                    missed = true;
                    self.state.fetch_and(!MISSED, Ordering::AcqRel);
                }
            }
        }
    }

    /// For someone who plans: whether to leave it out.  If it is claimed,
    /// its runner is told to replan it, so whatever was requested before
    /// this call is seen by us or by the runner.
    fn left_out(&self) -> bool {
        let mut s = self.state.load(Ordering::Acquire);
        if s & RUNNING != 0 {
            s = self.state.fetch_or(MISSED, Ordering::AcqRel);
        }
        s & (RUNNING | DEAD) != 0
    }

    /// [`due_time`](Self::due_time), or `NEVER` if it cannot start now.
    fn due(&self) -> u64 {
        if self.left_out() { NEVER } else { self.due_time() }
    }

    /// When the keeper should run it: once the blocked parties' lost time
    /// since it became ready exceeds the poll's and the keeper's cost.
    fn due_time(&self) -> u64 {
        let ready = self.ready();
        if ready == NEVER {
            return NEVER;
        }
        let o = self.home.options();
        let delay = match self.blocked() {
            0 => ns(o.idle_cap),
            w => (self.cost.load(Ordering::Relaxed) + ns(o.keeper_cost)) / w,
        };
        ready.saturating_add(delay)
    }

    /// When a worker that loses nothing by it may run it.
    fn half_due(&self) -> u64 {
        if self.left_out() { NEVER } else { self.ready() }
    }

    /// Blocked parties per nanosecond of cost, scaled: the order idle
    /// workers run ready duties in.
    fn value(&self) -> u64 {
        (self.blocked() << 20) / self.cost.load(Ordering::Relaxed).max(1)
    }

    fn request(&self, at: u64) {
        // Release: a run that takes the request sees what led to it.
        self.ready.fetch_min(at, Ordering::Release);
        replan(self);
    }
}

/// A registered duty of a [`DutyRegistry`]; dropping it unregisters it.
pub struct DutyHandle<C = StdClock>(Arc<Inner>, PhantomData<fn() -> C>);

/// See [`DutyHandleLike::requester`].
pub struct DutyRequester<C = StdClock>(Arc<Inner>, PhantomData<fn() -> C>);

impl<C> Clone for DutyRequester<C> {
    fn clone(&self) -> Self {
        DutyRequester(Arc::clone(&self.0), PhantomData)
    }
}

impl<C: RegistryClock> DutyWaitHint for DutyHandle<C> {
    fn set_num_blocked_hint(&self, n: u32) {
        self.0.hint.store(n, Ordering::Relaxed);
        replan(&self.0);
    }
}

impl<C: RegistryClock> DutyWaitHint for DutyRequester<C> {
    fn set_num_blocked_hint(&self, n: u32) {
        self.0.hint.store(n, Ordering::Relaxed);
        replan(&self.0);
    }
}

impl<C: RegistryClock> DutyRequesterLike for DutyRequester<C> {
    type Time = C::Time;

    #[inline]
    fn request(&self, at: C::Time) {
        self.0.request(C::to_ns(at));
    }
}

impl<C: RegistryClock> DutyHandleLike for DutyHandle<C> {
    type Time = C::Time;
    type Requester = DutyRequester<C>;

    #[inline]
    fn request(&self, at: C::Time) {
        self.0.request(C::to_ns(at));
    }

    fn requester(&self) -> DutyRequester<C> {
        DutyRequester(Arc::clone(&self.0), PhantomData)
    }

    fn stats(&self) -> DutyStats {
        DutyStats {
            keeper_polls: self.0.keeper_polls.load(Ordering::Relaxed),
            worker_polls: self.0.worker_polls.load(Ordering::Relaxed),
        }
    }
}

impl<C> Drop for DutyHandle<C> {
    fn drop(&mut self) {
        let home = self.0.home;
        let mut reg = home.reg.lock().unwrap();
        reg.retain(|d| !Arc::ptr_eq(d, &self.0));
        home.active.fetch_sub(1, Ordering::Relaxed);
        if self.0.pulls {
            home.pulls.fetch_sub(1, Ordering::Relaxed);
        }
        drop(reg);
        // No run starts from here on; wait for one in progress, unless it
        // is what drops the duty.
        let old = self.0.state.fetch_or(DEAD, Ordering::AcqRel);
        if old & RUNNING == 0 || Frame::runs_here(&self.0) {
            return;
        }
        // (The run may need this very worker: yield the way its host says.)
        while self.0.state.load(Ordering::Acquire) & RUNNING != 0 {
            match &self.0.host {
                // (A duty's step must not suspend.)
                Some(h) if !Frame::any_here() => h.yield_now(),
                _ => std::thread::yield_now(),
            }
        }
    }
}

/// The duties in the middle of a step on this thread, innermost first
/// (a step does not suspend, so it stays on its thread; a
/// [`SyncWaitingDuty`]'s run may, and is not recorded).
struct Frame {
    duty: *const Inner,
    outer: *const Frame,
}

thread_local! {
    static FRAMES: Cell<*const Frame> = const { Cell::new(std::ptr::null()) };
}

impl Frame {
    /// Never inlined: a caller on a task must not keep the address of
    /// another thread's cell.
    #[inline(never)]
    fn swap(f: *const Frame) -> *const Frame {
        FRAMES.replace(f)
    }

    /// Whether the caller is in some duty's step.
    #[inline(never)]
    fn any_here() -> bool {
        !FRAMES.get().is_null()
    }

    #[inline(never)]
    fn runs_here(d: &Arc<Inner>) -> bool {
        let mut f = FRAMES.get();
        // SAFETY: frames live on this thread's stack until their steps end.
        while let Some(x) = unsafe { f.as_ref() } {
            if std::ptr::eq(x.duty, Arc::as_ptr(d)) {
                return true;
            }
            f = x.outer;
        }
        false
    }
}

/// Settings of a [`DutyRegistry`].
#[derive(Clone, Copy, Debug)]
pub struct DutyOptions {
    /// How long an idle worker searches (running the duties) before it
    /// parks while some duty reports parties blocked on it (see
    /// [`DutyRegistry::wait_spin_ns`]).
    pub wait_spin: Duration,
    /// Run the keeper at background QoS (macOS; see the keeper).
    pub background_keeper: bool,
    /// What waking the keeper for a poll costs, in the keeper's decision
    /// when to run a ready duty (see the module doc).
    pub keeper_cost: Duration,
    /// How long a ready duty that no one is blocked on may wait for a
    /// worker before the keeper runs it (so that every duty runs).
    pub idle_cap: Duration,
}

impl DutyOptions {
    /// 100 us of searching, keeper at normal QoS, keeper cost 20 us, cap
    /// 1 ms.
    pub const DEFAULT: DutyOptions = DutyOptions {
        wait_spin: Duration::from_micros(100),
        background_keeper: false,
        keeper_cost: Duration::from_micros(20),
        idle_cap: Duration::from_millis(1),
    };

    /// [`DEFAULT`](Self::DEFAULT), overridden by `CMPTH_WAIT_SPIN_US`,
    /// `CMPTH_DUTY_QOS=background`, `CMPTH_DUTY_KEEPER_COST_US`,
    /// and `CMPTH_DUTY_CAP_US`.
    pub fn from_env() -> DutyOptions {
        let mut c = DutyOptions::DEFAULT;
        let us = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok()).map(Duration::from_micros);
        if let Some(d) = us("CMPTH_WAIT_SPIN_US") {
            c.wait_spin = d;
        }
        if let Some(d) = us("CMPTH_DUTY_KEEPER_COST_US") {
            c.keeper_cost = d;
        }
        if let Some(d) = us("CMPTH_DUTY_CAP_US") {
            c.idle_cap = d;
        }
        if std::env::var("CMPTH_DUTY_QOS").as_deref() == Ok("background") {
            c.background_keeper = true;
        }
        c
    }
}

/// A set of duties with one keeper thread, served by the idle workers of
/// the systems whose [`DutyDomain`] names it.  Make one a `static`, and a
/// domain that names it:
///
/// ```
/// use std::time::Duration;
/// use cmpth::{DutyOptions, DutyDomain, DutyRegistry, DutyService, StdClock};
///
/// static MINE: DutyRegistry = DutyRegistry::new(DutyOptions::DEFAULT);
///
/// pub struct MyDuties;
/// impl DutyDomain for MyDuties {
///     type Clock = StdClock;
///     fn registry() -> &'static DutyRegistry {
///         &MINE
///     }
/// }
///
/// let d = MyDuties::duty(Duration::from_millis(1), Duration::from_millis(8), || false);
/// drop(d);
/// ```
pub struct DutyRegistry {
    reg: Mutex<Vec<Arc<Inner>>>,
    keeper: OnceLock<std::thread::Thread>,
    /// Number of registered duties.
    active: AtomicUsize,
    /// Number of registered duties that report [`DutyBase::num_blocked`](crate::traits::DutyBase::num_blocked).
    pulls: AtomicUsize,
    /// Earliest time some duty is half due, as of its last poll (touches
    /// only make it later; a request lowers it): idle
    /// workers take the lock only after it.
    half_due: AtomicU64,
    /// When the keeper plans to wake up.
    planned: AtomicU64,
    /// A parked worker keeps the duties' due times (but the waiting ones')
    /// (see [`park_timeout`](Self::park_timeout)) ...
    timed: AtomicBool,
    /// ... and wakes up at this time.
    timed_until: AtomicU64,
    /// Pools' seats offered to the keeper, earliest first.
    seats: Mutex<std::collections::VecDeque<Arc<dyn KeeperSeat>>>,
    /// `seats` is not empty.
    seat_offered: AtomicBool,
    /// `None`: read from the environment on first use.
    init: Option<DutyOptions>,
    options: OnceLock<DutyOptions>,
}

static GLOBAL: DutyRegistry = DutyRegistry::with_init(None);

impl DutyRegistry {
    pub const fn new(options: DutyOptions) -> DutyRegistry {
        DutyRegistry::with_init(Some(options))
    }

    const fn with_init(init: Option<DutyOptions>) -> DutyRegistry {
        DutyRegistry {
            reg: Mutex::new(Vec::new()),
            keeper: OnceLock::new(),
            active: AtomicUsize::new(0),
            pulls: AtomicUsize::new(0),
            half_due: AtomicU64::new(0),
            planned: AtomicU64::new(NEVER),
            timed: AtomicBool::new(false),
            timed_until: AtomicU64::new(NEVER),
            seats: Mutex::new(std::collections::VecDeque::new()),
            seat_offered: AtomicBool::new(false),
            init,
            options: OnceLock::new(),
        }
    }

    /// The process-wide registry: [`GlobalDuties`] and [`NoDuties`] register
    /// in it, and the timers behind [`DutyService::sleep`] are a duty of
    /// it.  Configured by [`DutyOptions::from_env`].
    pub fn global() -> &'static DutyRegistry {
        &GLOBAL
    }

    pub fn options(&self) -> &DutyOptions {
        self.options.get_or_init(|| self.init.unwrap_or_else(DutyOptions::from_env))
    }

    /// [`DutyService::register`] in this registry, on clock `C`.
    pub fn register<C: RegistryClock, D: Duty<Time = C::Time>>(&'static self, first: Option<C::Time>, duty: D) -> DutyHandle<C> {
        let w = RunWork::<C, _>(Plain(duty), PhantomData);
        DutyHandle(self.register_ns(first.map(C::to_ns), Box::new(w), D::HAS_NUM_BLOCKED, Kind::Plain), PhantomData)
    }

    /// [`DutyService::register_sync_waiting_in`] in this registry, on
    /// clock `C`.
    pub fn register_sync_waiting<C: RegistryClock, D: SyncWaitingDuty<Time = C::Time>>(
        &'static self,
        first: Option<C::Time>,
        duty: D,
        host: impl DutyTaskHost,
    ) -> DutyHandle<C> {
        let w = RunWork::<C, _>(Waiting(duty), PhantomData);
        let i = self.register_full(first.map(C::to_ns), Box::new(w), D::HAS_NUM_BLOCKED, Kind::SyncWaiting, Some(Box::new(host)));
        DutyHandle(i, PhantomData)
    }

    /// [`DutyService::register_async_waiting`] in this registry, on clock
    /// `C`.
    pub fn register_async_waiting<C: RegistryClock, D: AsyncWaitingDuty<Time = C::Time>>(
        &'static self,
        first: Option<C::Time>,
        duty: D,
    ) -> DutyHandle<C> {
        let w = AsyncWork::<C, D> { duty: Arc::new(duty), fut: UnsafeCell::new(None), _c: PhantomData };
        DutyHandle(self.register_ns(first.map(C::to_ns), Box::new(w), D::HAS_NUM_BLOCKED, Kind::AsyncWaiting), PhantomData)
    }

    fn register_ns(&'static self, first: Option<u64>, work: Box<dyn Work>, pulls: bool, kind: Kind) -> Arc<Inner> {
        self.register_full(first, work, pulls, kind, None)
    }

    fn register_full(
        &'static self,
        first: Option<u64>,
        work: Box<dyn Work>,
        pulls: bool,
        kind: Kind,
        host: Option<Box<dyn DutyTaskHost>>,
    ) -> Arc<Inner> {
        let ready = first.unwrap_or(NEVER);
        let inner = Arc::new_cyclic(|me| Inner {
            home: self,
            work,
            pulls,
            waits: kind == Kind::SyncWaiting,
            state: AtomicU8::new(0),
            host,
            pending: AtomicBool::new(false),
            waker: (kind == Kind::AsyncWaiting).then(|| Waker::from(Arc::new(DutyWaker(me.clone())))),
            ready: AtomicU64::new(ready),
            last: AtomicU64::new(0),
            hint: AtomicU32::new(0),
            cost: AtomicU64::new(1000),
            keeper_polls: AtomicU64::new(0),
            worker_polls: AtomicU64::new(0),
        });
        self.reg.lock().unwrap().push(Arc::clone(&inner));
        self.active.fetch_add(1, Ordering::Relaxed);
        if pulls {
            self.pulls.fetch_add(1, Ordering::Relaxed);
        }
        self.keeper.get_or_init(|| {
            std::thread::Builder::new().name("cmpth-duty-keeper".into()).spawn(move || self.keep()).unwrap().thread().clone()
        });
        replan(&inner);
        inner
    }
}

/// A [`DutyService`] backed by a [`DutyRegistry`]: duties go to
/// [`registry`](Self::registry), and the idle workers of a system whose
/// `Duties` this is serve [`served`](Self::served).
pub trait DutyDomain: Send + Sync + 'static {
    /// The clock duties of this domain name times on.
    type Clock: RegistryClock;

    fn registry() -> &'static DutyRegistry;

    /// The registry the workers serve; `None`: none, and the idle
    /// policies' duty calls compile away.
    #[inline(always)]
    fn served() -> Option<&'static DutyRegistry> {
        Some(Self::registry())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Plain,
    SyncWaiting,
    AsyncWaiting,
}

impl<D: DutyDomain> DutyService for D {
    type Clock = D::Clock;
    type Handle = DutyHandle<D::Clock>;
    type Sleep = Sleep;

    fn register(first: Option<TimeOf<D>>, duty: impl Duty<Time = TimeOf<D>>) -> DutyHandle<D::Clock> {
        D::registry().register::<D::Clock, _>(first, duty)
    }

    fn register_sync_waiting_in(
        first: Option<TimeOf<D>>,
        duty: impl SyncWaitingDuty<Time = TimeOf<D>>,
        host: impl DutyTaskHost,
    ) -> DutyHandle<D::Clock> {
        D::registry().register_sync_waiting::<D::Clock, _>(first, duty, host)
    }

    fn register_async_waiting(first: Option<TimeOf<D>>, duty: impl AsyncWaitingDuty<Time = TimeOf<D>>) -> DutyHandle<D::Clock> {
        D::registry().register_async_waiting::<D::Clock, _>(first, duty)
    }

    /// The timers are a duty of the process-wide registry, whichever the
    /// domain: its keeper and the workers that serve it fire them.
    fn sleep(d: Duration) -> Sleep {
        sleep(d)
    }
}

/// The process-wide registry ([`DutyRegistry::global`]).  The default.
pub struct GlobalDuties;

impl DutyDomain for GlobalDuties {
    type Clock = StdClock;

    #[inline(always)]
    fn registry() -> &'static DutyRegistry {
        DutyRegistry::global()
    }
}

/// Duties go to the process-wide registry, but the workers serve none: for
/// a pool that must not run anyone's polls (one nested in another that
/// serves them, or a benchmark).  The keeper and other pools still run
/// them.
pub struct NoDuties;

impl DutyDomain for NoDuties {
    type Clock = StdClock;

    #[inline(always)]
    fn registry() -> &'static DutyRegistry {
        DutyRegistry::global()
    }

    #[inline(always)]
    fn served() -> Option<&'static DutyRegistry> {
        None
    }
}

static EPOCH: OnceLock<Instant> = OnceLock::new();

fn epoch() -> Instant {
    *EPOCH.get_or_init(Instant::now)
}

pub(crate) fn now_ns() -> u64 {
    epoch().elapsed().as_nanos() as u64
}

pub(crate) fn ns(d: Duration) -> u64 {
    d.as_nanos().min(NEVER as u128 - 1) as u64
}

/// `i` may be due earlier than planned: tell idle workers and the keeper.
fn replan(i: &Inner) {
    let r = i.home;
    r.lower_half_due(i.half_due());
    // A parked worker's deadline only moves when it wakes: the keeper
    // covers anything earlier.  Its fence pairs with the keeper's: either
    // it sees our due time or we see its plan.
    r.wake_keeper_by(if i.waits { i.half_due() } else { i.due() });
}

/// Run `d`, claimed by the caller, and plan its next run.  A request made
/// before the run starts is cleared with the plan: the run satisfies it.
/// One made during the run stays, and so does a wake of a future's run
/// during its segment.  If the run panics (the panic hook has reported it),
/// the duty is dead: its runner may be the keeper or an unrelated task's
/// worker, so the panic goes no further.
fn run(d: &Inner, by_keeper: bool) {
    d.ready.swap(NEVER, Ordering::AcqRel);
    let t0 = now_ns();
    let waker = d.waker.as_ref().unwrap_or(Waker::noop());
    let step = || d.work.step(t0, &mut Context::from_waker(waker));
    let step = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if d.waits {
            return step();
        }
        let mut f = Frame { duty: d, outer: std::ptr::null() };
        f.outer = Frame::swap(&f);
        struct Leave(*const Frame);
        impl Drop for Leave {
            fn drop(&mut self) {
                Frame::swap(self.0);
            }
        }
        let _leave = Leave(f.outer);
        step()
    }));
    let t1 = now_ns();
    let c = t1.saturating_sub(t0);
    let avg = d.cost.load(Ordering::Relaxed);
    d.cost.store((avg * 7 + c) / 8, Ordering::Relaxed);
    match step {
        Ok(Poll::Ready(next)) => {
            d.pending.store(false, Ordering::Relaxed);
            d.last.store(t1, Ordering::Relaxed);
            if let Some(t) = next {
                d.ready.fetch_min(t, Ordering::Relaxed);
            }
        }
        Ok(Poll::Pending) => d.pending.store(true, Ordering::Relaxed),
        Err(_) => {
            d.state.fetch_or(DEAD, Ordering::Relaxed);
        }
    }
    let c = if by_keeper { &d.keeper_polls } else { &d.worker_polls };
    c.fetch_add(1, Ordering::Relaxed);
}

/// Claim `d`, which was ready a moment ago, and run it if it still is
/// (another runner may have been faster).
fn run_ready(d: &Inner, by_keeper: bool) {
    if !d.claim() {
        return;
    }
    let ready = if by_keeper { d.due_time() } else { d.ready() };
    if now_ns() >= ready {
        run(d, by_keeper);
    }
    d.release();
}

/// Claim the waiting duty `d` and start a run of it: as a task of the
/// pool the calling thread works for (a worker, or the keeper in its
/// seat), else, if `may_block`, on a stack of its own on this thread
/// until it ends.  If the pool does not take it, the duty stays ready, from
/// `retry` on.
fn start_ready(d: &Arc<Inner>, by_keeper: bool, may_block: bool, retry: impl Fn(u64) -> u64) {
    if !d.claim() {
        return;
    }
    if now_ns() < d.ready() {
        return d.release();
    }
    let host = d.host.as_deref().expect("a waiting duty has a host");
    let d2 = Arc::clone(d);
    let job: DutyJob = Box::new(move || {
        run(&d2, by_keeper);
        d2.release();
    });
    let job = match host.start(job) {
        Ok(()) => return,
        Err(job) if may_block => match host.run_blocking(job) {
            Ok(()) => return,
            Err(job) => job,
        },
        Err(job) => job,
    };
    drop(job);
    let ready = d.ready.swap(NEVER, Ordering::AcqRel);
    d.ready.fetch_min(retry(ready), Ordering::Release);
    d.release();
}

/// A pool's seat for the keeper: sitting in it, the keeper is a worker of
/// that pool that runs only its duty tasks (and the registry's duties).
pub(crate) trait KeeperSeat: Send + Sync {
    /// On the keeper thread: work in the pool, calling
    /// [`DutyRegistry::keep_round`] with the seat until the pool closes it.
    fn sit(&self, reg: &'static DutyRegistry);
}

/// What the keeper sees of the seat it sits in.
pub(crate) trait SeatRound {
    /// Since when the pool's duty queue has tasks (`NEVER`: since its last
    /// run of them).
    fn tasks_ready_at(&self) -> u64;
    /// Run the pool's duty tasks until its duty queue is empty.
    fn run_tasks(&self);
}

impl DutyRegistry {
    /// Work out `half_due` anew: raise it first ([`reset_half_due`]), then
    /// look at the duties and lower it.
    ///
    /// [`reset_half_due`]: Self::reset_half_due
    fn update_half_due(&self, duties: &[Arc<Inner>]) {
        self.reset_half_due();
        self.lower_half_due(duties.iter().map(|d| d.half_due()).min().unwrap_or(NEVER));
    }

    /// Before looking at the duties to work out `half_due`: a lowering this
    /// overwrites is one whose cause (a request) the caller then sees; a
    /// later one stays.
    fn reset_half_due(&self) {
        self.half_due.swap(NEVER, Ordering::AcqRel);
    }

    fn lower_half_due(&self, to: u64) {
        self.half_due.fetch_min(to, Ordering::Release);
    }

    /// Offer the keeper a seat in a pool.  It sits in one at a time: in
    /// the earliest offered of the pools still open, once it left the one
    /// it sits in.
    pub(crate) fn offer_seat(&self, s: Arc<dyn KeeperSeat>) {
        let mut g = self.seats.lock().unwrap();
        g.push_back(s);
        self.seat_offered.store(true, Ordering::Release);
        drop(g);
        self.wake_keeper();
    }

    /// Take back an offered seat; false if the keeper took it already.
    pub(crate) fn withdraw_seat(&self, s: *const ()) -> bool {
        let mut g = self.seats.lock().unwrap();
        let Some(i) = g.iter().position(|x| std::ptr::eq(Arc::as_ptr(x) as *const (), s)) else { return false };
        g.remove(i);
        self.seat_offered.store(!g.is_empty(), Ordering::Relaxed);
        true
    }

    fn take_seat(&self) -> Option<Arc<dyn KeeperSeat>> {
        if !self.seat_offered.load(Ordering::Acquire) {
            return None;
        }
        let mut g = self.seats.lock().unwrap();
        let s = g.pop_front();
        self.seat_offered.store(!g.is_empty(), Ordering::Relaxed);
        s
    }

    /// Wake the keeper (to look at its seat, or at a new due time).
    pub(crate) fn wake_keeper(&self) {
        if let Some(k) = self.keeper.get() {
            k.unpark();
        }
    }

    /// Wake the keeper if it plans to look later than `at`.  Its plan is
    /// lowered too: awake, it only looks at that.
    pub(crate) fn wake_keeper_by(&self, at: u64) {
        std::sync::atomic::fence(Ordering::SeqCst);
        if at < self.planned.load(Ordering::Relaxed) {
            self.planned.fetch_min(at, Ordering::Relaxed);
            if let Some(k) = self.keeper.get() {
                k.unpark();
            }
        }
    }

    /// The keeper thread.
    fn keep(&'static self) {
        // `background_keeper` (`CMPTH_DUTY_QOS=background`) runs the keeper
        // at background QoS.  macOS then coalesces its timers: a 20 us
        // period becomes polls milliseconds apart (100 ms: 11 polls instead
        // of about 400), so the period no longer means what it says.
        // Measured with a transport's progress as the duty (4 processes,
        // medians of 7): fork-join tasks that need the peers' progress
        // 0.64 s without the duty, 0.28 / 0.29 / 0.43 / 0.72 s at 20 / 100
        // / 200 / 500 us, 0.32 s at background and 20 us; a barrier-bound
        // loop 0.183 s without, 0.210 / 0.205 / 0.195 s at 20 / 100 / 500
        // us, 0.192 s at background.
        if self.options().background_keeper {
            sys::background();
        }
        loop {
            match self.take_seat() {
                Some(seat) => seat.sit(self),
                None => self.keep_round(None),
            }
        }
    }

    /// One round of the keeper: run what is due, then wait for what is
    /// next.  `seat`: the pool it sits in, whose duty tasks it runs once
    /// they waited the keeper's cost (idle workers of the pool take them
    /// at once).  Returns early when a seat is offered.
    pub(crate) fn keep_round(&'static self, seat: Option<&dyn SeatRound>) {
        // Until the plan below is stored, any replan unparks us.  The
        // fence pairs with `replan`'s: either it sees this or we see the
        // due time it stored.
        self.planned.store(NEVER, Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::SeqCst);
        let mut plain = Vec::new();
        let mut waiting = Vec::new();
        let mut tasks = false;
        let (next, pulled, again) = {
            let reg = self.reg.lock().unwrap();
            let now = now_ns();
            // Due times of the duties only the keeper runs, and of the
            // others, which a timed parked worker may cover.
            let (mut mine, mut any, mut pulled) = (NEVER, NEVER, false);
            for d in reg.iter() {
                if d.waits {
                    let ready = d.half_due();
                    if now >= ready {
                        waiting.push(Arc::clone(d));
                    } else {
                        mine = mine.min(ready);
                    }
                    continue;
                }
                let due = d.due();
                if now >= due {
                    plain.push(Arc::clone(d));
                    continue;
                }
                // (One that runs now: its runner tells us the next time.)
                pulled |= due != NEVER && d.pulled() != 0;
                any = any.min(due);
            }
            self.update_half_due(&reg);
            if let Some(s) = seat {
                let t = s.tasks_ready_at();
                if t != NEVER {
                    let due = t.saturating_add(ns(self.options().keeper_cost));
                    if now >= due {
                        tasks = true;
                    } else {
                        mine = mine.min(due);
                    }
                }
            }
            let until = self.timed_until.load(Ordering::Relaxed);
            if self.timed.load(Ordering::Acquire) && any >= until && until != NEVER {
                // Covered: look again only if the worker fails to renew.
                any = until.saturating_add(TIMED_SLACK);
            }
            let busy = tasks || !plain.is_empty() || !waiting.is_empty();
            let next = if busy { 0 } else { mine.min(any) };
            // Something came up while we planned: plan again.
            let again = self.planned.swap(next, Ordering::Relaxed) != NEVER;
            (next, pulled, again)
        };
        // Without the lock.  The next round plans again.
        for d in &plain {
            run_ready(d, true);
        }
        if !waiting.is_empty() || tasks {
            for d in &waiting {
                // Not taken: the keeper sits in a pool of the duty's
                // system that no longer takes duty tasks (it shuts down,
                // and the keeper leaves it soon).  Try again a little
                // later.
                start_ready(d, true, true, |_| now_ns().saturating_add(SEAT_RETRY));
            }
            // In a seat, the runs just started are duty tasks of its pool:
            // run them (and any others waiting) now.
            if let Some(s) = seat {
                s.run_tasks();
            }
            return;
        }
        if !plain.is_empty() || again {
            return;
        }
        if seat.is_none() && self.seat_offered.load(Ordering::Relaxed) {
            return;
        }
        if pulled && next.saturating_sub(now_ns()) <= KEEPER_SPIN_MAX {
            // Someone is blocked on a duty, and it is due in less than
            // a sleep's timer resolves: stay awake, yielding the CPU,
            // until the plan is due.
            while now_ns() < self.planned.load(Ordering::Relaxed) {
                std::thread::yield_now();
            }
            return;
        }
        // A replan between the store above and the park unparks us
        // first, and `park` then returns at once.
        if next == NEVER {
            std::thread::park();
        } else {
            std::thread::park_timeout(Duration::from_nanos(next.saturating_sub(now_ns()).max(1000)));
        }
    }

    // --- for idle policies (through `IdleCx`) ----------------------------

    /// Run the duties that are half due.  Idle policies call it where they
    /// already do something slow (yield the thread, or before sleeping).
    /// Never inlined: inlined into `SpinIdle`'s loop, the rarely taken
    /// check alone made a one-worker fork-join fib 4.5 % slower.
    #[inline(never)]
    pub fn run_idle(&self) {
        if self.active.load(Ordering::Relaxed) != 0 {
            self.idle_slow();
        }
    }

    #[cold]
    fn idle_slow(&self) {
        let now = now_ns();
        // A duty that reports who is blocked on it may be ready whatever
        // `half_due` says.
        if now < self.half_due.load(Ordering::Relaxed) && self.pulls.load(Ordering::Relaxed) == 0 {
            return;
        }
        let Ok(reg) = self.reg.try_lock() else { return };
        // The ready ones, most valuable first; seldom more than a few.
        let mut ready: Vec<Arc<Inner>> = Vec::new();
        let mut half_due = NEVER;
        self.reset_half_due();
        for d in reg.iter() {
            let t = d.half_due();
            if now >= t {
                ready.push(Arc::clone(d));
            } else {
                half_due = half_due.min(t);
            }
        }
        // We run the first now; other idle workers may take the rest.
        self.lower_half_due(if ready.len() > 1 { now } else { half_due });
        if ready.len() > 1 {
            ready.sort_by_cached_key(|d| std::cmp::Reverse(d.value()));
        }
        drop(reg);
        for d in &ready {
            if d.waits {
                // Started as a task of this worker's pool, if it takes
                // duty tasks; it runs when a worker is idle, or the keeper
                // takes it.
                start_ready(d, false, false, |ready| ready);
            } else {
                run_ready(d, false);
            }
        }
    }

    /// How long an idle worker searches (running the duties) before it
    /// parks while some duty reports parties blocked on it: what they wait
    /// for may need this process's progress, or arrive soon.  0 if none, else
    /// [`DutyOptions::wait_spin`] (100 us by default).  Measured with a
    /// transport whose one-sided operations need the target's progress (4
    /// processes, medians of 7, time / energy): a barrier-bound loop 0.191
    /// s / 4.24 J spinning, 0.318 / 5.02 parked at once, 0.224 / 4.08 at
    /// 100 us, 0.223 / 4.12 at 500 us; a dynamically scheduled loop with
    /// idle workers 0.091 s / 8.6 J spinning, 0.092 / 4.4, 0.090 / 5.2,
    /// 0.091 / 5.7.
    #[inline(never)]
    pub fn wait_spin_ns(&self) -> u64 {
        if !self.any_pulled() {
            return 0;
        }
        ns(self.options().wait_spin)
    }

    /// Whether some duty reports parties blocked on it (`false` if the
    /// registry is busy).
    fn any_pulled(&self) -> bool {
        if self.pulls.load(Ordering::Relaxed) == 0 {
            return false;
        }
        self.reg.try_lock().is_ok_and(|reg| reg.iter().any(|d| d.pulled() != 0))
    }

    /// Called by a worker about to park, `*timed` telling whether it
    /// already keeps the duties' due times: if no other parked worker
    /// does, this one does (`*timed` becomes true), and must park at most
    /// the returned time.  Waking up, it runs the due duties on its way
    /// back to sleep (the idle hook before it parks) and keeps the role; a
    /// task they wake runs on it directly.  It gives the role up
    /// ([`idle_done`](Self::idle_done)) when it finds work.  Meanwhile the
    /// keeper sleeps.
    #[inline(never)]
    pub fn park_timeout(&self, timed: &mut bool) -> Option<Duration> {
        if self.active.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let Ok(reg) = self.reg.try_lock() else {
            // The keeper is busy with the registry: a holder keeps its last
            // wake-up time rather than sleeping without one.
            if !*timed {
                return None;
            }
            let until = self.timed_until.load(Ordering::Relaxed);
            return Some(Duration::from_nanos(until.saturating_sub(now_ns()).max(1000)));
        };
        // One that runs now has no due time yet, but likely has one soon:
        // look again after the keeper's cost, as for one that just ran.
        let soon = || now_ns().saturating_add(ns(self.options().keeper_cost));
        let next = reg
            .iter()
            .filter(|d| !d.waits)
            .map(|d| if d.state.load(Ordering::Relaxed) & RUNNING != 0 { soon() } else { d.due() })
            .min()
            .unwrap_or(NEVER);
        drop(reg);
        if next == NEVER {
            if *timed {
                self.idle_done(timed);
            }
            return None;
        }
        if !*timed {
            // Taken, unless its holder stopped renewing it (a worker that
            // exited holding it never found work to give it up).
            let until = self.timed_until.load(Ordering::Relaxed);
            if self.timed.swap(true, Ordering::AcqRel) && (until == NEVER || now_ns() < until.saturating_add(TIMED_SLACK)) {
                return None;
            }
            *timed = true;
        } else {
            self.timed.store(true, Ordering::Release);
        }
        self.timed_until.store(next, Ordering::Relaxed);
        Some(Duration::from_nanos(next.saturating_sub(now_ns()).max(1000)))
    }

    /// A worker that kept the due times found work (see
    /// [`park_timeout`](Self::park_timeout)).
    #[cold]
    pub fn idle_done(&self, timed: &mut bool) {
        *timed = false;
        self.release_timed();
    }

    /// A pool shuts down: its workers exit without finding work, so one may
    /// hold the role.  If another pool's worker holds it, it takes it back
    /// when it next renews.
    pub fn release_timed(&self) {
        self.timed_until.store(NEVER, Ordering::Relaxed);
        self.timed.store(false, Ordering::Release);
        if let Some(k) = self.keeper.get() {
            k.unpark();
        }
    }
}

/// How long past a timed worker's wake-up time the keeper still trusts it
/// (it may have found work, or exited, without saying so yet).
const TIMED_SLACK: u64 = 1_000_000;

/// How soon the keeper in a seat retries a waiting duty its pool did not
/// take (it is shutting down).
const SEAT_RETRY: u64 = 100_000;

/// The keeper stays awake for a duty someone is blocked on if it is due
/// within this time (longer delays are left to a sleep's timer).
const KEEPER_SPIN_MAX: u64 = 1_000_000;

// ---------------------------------------------------------------------------
// Timers
// ---------------------------------------------------------------------------

struct TimerSlot {
    fired: AtomicBool,
    waker: Mutex<Option<Waker>>,
}

#[derive(Default)]
struct TimerQueue {
    heap: BinaryHeap<Reverse<(u64, u64)>>,
    slots: std::collections::HashMap<u64, Arc<TimerSlot>>,
}

struct Timers {
    q: Mutex<TimerQueue>,
    seq: AtomicU64,
    duty: OnceLock<Arc<Inner>>,
}

static TIMERS: OnceLock<Timers> = OnceLock::new();

fn timers() -> &'static Timers {
    let t = TIMERS.get_or_init(|| Timers {
        q: Mutex::new(TimerQueue::default()),
        seq: AtomicU64::new(0),
        duty: OnceLock::new(),
    });
    // Never dropped: the timers live as long as the process.
    // A sleeper is blocked on every timer.
    t.duty.get_or_init(|| {
        let d = DutyRegistry::global().register_ns(None, Box::new(TimerWork), false, Kind::Plain);
        d.hint.store(1, Ordering::Relaxed);
        d
    });
    t
}

/// The timer duty, on the registry's nanoseconds.
struct TimerWork;

impl Work for TimerWork {
    fn step(&self, now: u64, _cx: &mut Context<'_>) -> Poll<Option<u64>> {
        Poll::Ready(fire_timers(now))
    }

    fn num_blocked(&self) -> u32 {
        0
    }
}

/// The timer duty's run: wake every sleeper whose time has come; the next
/// run is the earliest time left.
fn fire_timers(now: u64) -> Option<u64> {
    let t = TIMERS.get().unwrap();
    let mut woken = Vec::new();
    let next;
    {
        let mut q = t.q.lock().unwrap();
        while let Some(&Reverse((at, id))) = q.heap.peek() {
            if at > now {
                break;
            }
            q.heap.pop();
            if let Some(s) = q.slots.remove(&id) {
                s.fired.store(true, Ordering::Release);
                if let Some(w) = s.waker.lock().unwrap().take() {
                    woken.push(w);
                }
            }
        }
        next = q.heap.peek().map(|&Reverse((at, _))| at);
    }
    for w in woken {
        w.wake();
    }
    next
}

/// A future that resolves at a given time (see [`DutyService::sleep`]).
pub struct Sleep {
    at: u64,
    slot: Option<(u64, Arc<TimerSlot>)>,
}

/// Sleep for `d`: on a ULT (through `block_on`) or in a stackless task,
/// the task suspends and its worker may run others or park; an idle worker
/// or the keeper wakes it.  Precision is the keeper's (tens of
/// microseconds), not better.
fn sleep(d: Duration) -> Sleep {
    Sleep { at: now_ns().saturating_add(ns(d)), slot: None }
}

impl Future for Sleep {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let this = self.get_mut();
        match &this.slot {
            None => {
                if now_ns() >= this.at {
                    return Poll::Ready(());
                }
                let t = timers();
                let id = t.seq.fetch_add(1, Ordering::Relaxed);
                let slot = Arc::new(TimerSlot { fired: AtomicBool::new(false), waker: Mutex::new(Some(cx.waker().clone())) });
                {
                    let mut q = t.q.lock().unwrap();
                    q.slots.insert(id, Arc::clone(&slot));
                    q.heap.push(Reverse((this.at, id)));
                }
                // After the push: a poll that starts later sees the entry.
                t.duty.get().unwrap().request(this.at);
                this.slot = Some((id, slot));
                Poll::Pending
            }
            Some((_, slot)) => {
                if slot.fired.load(Ordering::Acquire) {
                    return Poll::Ready(());
                }
                *slot.waker.lock().unwrap() = Some(cx.waker().clone());
                if slot.fired.load(Ordering::Acquire) {
                    return Poll::Ready(());
                }
                Poll::Pending
            }
        }
    }
}

impl Drop for Sleep {
    fn drop(&mut self) {
        if let Some((id, slot)) = self.slot.take() {
            // Never wake a task that stopped waiting: its waker may outlive
            // the task.  The heap entry fires harmlessly later.
            slot.waker.lock().unwrap().take();
            TIMERS.get().unwrap().q.lock().unwrap().slots.remove(&id);
        }
    }
}

#[cfg(target_os = "macos")]
mod sys {
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos: u32, rel: i32) -> i32;
    }

    pub(super) fn background() {
        // QOS_CLASS_BACKGROUND
        unsafe { pthread_set_qos_class_self_np(0x09, 0) };
    }
}

#[cfg(not(target_os = "macos"))]
mod sys {
    pub(super) fn background() {}
}
