//! The standard [`DutyService`]: duties in a [`DutyRegistry`], run by idle
//! workers and a backup runner.
//!
//! A duty becomes runnable at the time its last run (or a request) named,
//! or, while parties are blocked on it ([`Spec::blocked`]), from its last run
//! on.  From then on it is run by:
//!
//! 1. a worker that loses nothing by it: an idle worker, at the points
//!    where its idle policy already does something slow (yields its
//!    thread, or goes to sleep), or a task's `yield_now`;
//! 2. the backup runner, once the parties blocked on it, times the time it
//!    has been ready, exceed its cost plus what waking the runner costs
//!    ([`DutyOptions::keeper_cost`]), or, with no one blocked, after
//!    [`DutyOptions::idle_cap`].  It sleeps until then, however short that
//!    is: staying awake would take a whole CPU, and on a busy machine a
//!    thread that yields gets its CPU back only milliseconds later, one
//!    that sleeps soon after its time.
//!
//! Either runs the ready ones in order of value: the parties blocked on
//! each per nanosecond of its measured cost.
//!
//! The backup runner is a thread that sleeps in one place (`Sleeper`).
//! It is a plain thread at first; when a system that serves the registry
//! gets a background pool (`common::background`), that pool's worker takes
//! over and the plain thread ends.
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
//! # No request is lost
//!
//! Three parties, each writing before it reads, with a `SeqCst` fence in
//! between:
//!
//! * the backup runner says it plans (`planned = NEVER`), then looks at the
//!   duties, then plans its sleep;
//! * a request lowers the duty's time, then looks whether it runs, and if
//!   not, whether the runner's plan is later;
//! * who ran a duty gives up the claim, then reads the duty's time and
//!   tells the runner.  So a time found missing because the duty ran, or
//!   asked for meanwhile, is told to the runner afterwards.  Unless there
//!   was a request, the parties [`Spec::blocked`] reports do not count in
//!   that: the runner sees them when it next looks, within
//!   [`DutyOptions::idle_cap`].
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
use std::sync::atomic::{fence, AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use crossbeam_utils::CachePadded;

use crate::resumable::common::idle::futex;
pub(crate) use crate::traits::component::duty::ns;
use crate::traits::component::duty::NEVER;
use crate::traits::{AlarmLike, AlarmRingerLike, Blocked, Duty, DutyClock, DutyHandleLike, DutyRequesterLike, DutyService, DutyStats, Spec, TimeOf};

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
trait Work: Send {
    fn step(&mut self, now: u64) -> Option<u64>;
}

/// A [`Duty`] on clock `C`.
struct RunWork<C, D>(D, PhantomData<fn() -> C>);

impl<C: RegistryClock, D: Duty<Time = C::Time>> Work for RunWork<C, D> {
    fn step(&mut self, now: u64) -> Option<u64> {
        self.0.run(C::from_ns(now)).map(C::to_ns)
    }
}

/// A runner has claimed the duty: it runs, or is about to.
const RUNNING: u8 = 1;
/// Dropped, or its run panicked: never runs again.
const DEAD: u8 = 2;
/// With [`RUNNING`]: requested meanwhile, which its runner passes on.
const ASKED: u8 = 4;

struct Inner {
    home: &'static DutyRegistry,
    /// Touched only by the runner that claimed the duty.
    work: UnsafeCell<Box<dyn Work>>,
    /// See [`Spec`].
    blocked: Option<Arc<dyn Blocked>>,
    presumed: u32,
    /// [`RUNNING`], [`DEAD`] and [`ASKED`].
    state: AtomicU8,
    /// When it becomes runnable; `NEVER` if not planned.
    ready: AtomicU64,
    /// When its last run ended.
    last: AtomicU64,
    /// Moving average of a run's cost, nanoseconds.
    cost: AtomicU64,
    keeper_polls: AtomicU64,
    worker_polls: AtomicU64,
}

// SAFETY: `work` is only touched with the claim held.
unsafe impl Sync for Inner {}

impl Inner {
    /// Parties it reports blocked on it.  If that panics, the duty is dead,
    /// as if its run had: the caller may hold the registry's lock.
    fn pulled(&self) -> u32 {
        let Some(b) = &self.blocked else { return 0 };
        if self.state.load(Ordering::Relaxed) & DEAD != 0 {
            return 0;
        }
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| b.blocked())).unwrap_or_else(|_| {
            self.state.fetch_or(DEAD, Ordering::Relaxed);
            0
        })
    }

    /// Parties blocked until it runs, once it is ready.
    fn num_blocked(&self) -> u64 {
        u64::from(self.presumed) + u64::from(self.pulled())
    }

    /// When it became runnable: as planned, or since its last run while
    /// it reports parties blocked on it.
    fn ready(&self) -> u64 {
        let ready = self.ready.load(Ordering::Acquire);
        if self.pulled() != 0 { ready.min(self.last.load(Ordering::Relaxed)) } else { ready }
    }

    /// Take the right to run it, unless someone has it or it is dead.
    fn claim(&self) -> bool {
        self.state.compare_exchange(0, RUNNING, Ordering::AcqRel, Ordering::Relaxed).is_ok()
    }

    /// Give the claim back, then tell the others its next time (see the
    /// module doc).
    ///
    /// The parties [`blocked`](Self::blocked) reports do not count in what
    /// the backup runner is told, unless someone made a request: the
    /// runner sees them when it next looks, as when they appear.  Workers
    /// that wait run the duty again and again, and would wake it each time
    /// (a transport's progress on Linux: 10 times the context switches,
    /// 28 % more time).
    fn release(&self) {
        let old = self.state.fetch_and(!(RUNNING | ASKED), Ordering::AcqRel);
        if old & DEAD != 0 {
            return;
        }
        if old & ASKED != 0 {
            return self.replan();
        }
        fence(Ordering::SeqCst);
        self.home.lower_half_due(self.ready());
        // As the run named it, if it did: `ready` may be a little earlier
        // than what the runner planned with, and wake it for that.
        let ready = match self.ready.load(Ordering::Acquire) {
            NEVER => self.ready(),
            t => t,
        };
        self.home.wake_runner_by(self.due_after(ready, u64::from(self.presumed)));
    }

    /// Its time may be earlier than planned: tell idle workers and the
    /// backup runner.  Called after the change.
    fn replan(&self) {
        fence(Ordering::SeqCst);
        let mut s = self.state.load(Ordering::Acquire);
        while s != 0 {
            if s & DEAD != 0 {
                return;
            }
            // Its runner will do this when it is done.
            match self.state.compare_exchange_weak(s, s | ASKED, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(now) => s = now,
            }
        }
        self.home.lower_half_due(self.ready());
        self.home.wake_runner_by(self.due());
    }

    /// Whether it cannot start now.
    fn left_out(&self) -> bool {
        self.state.load(Ordering::Acquire) != 0
    }

    /// When the backup runner should run it: once the blocked parties' lost
    /// time since it became ready exceeds the run's and the runner's cost.
    fn due(&self) -> u64 {
        self.due_after(self.ready(), self.num_blocked())
    }

    /// The same for a duty ready at `ready` with `blocked` parties.
    fn due_after(&self, ready: u64, blocked: u64) -> u64 {
        if ready == NEVER {
            return NEVER;
        }
        let o = self.home.options();
        let delay = match blocked {
            0 => ns(o.idle_cap),
            w => (self.cost.load(Ordering::Relaxed) + ns(o.keeper_cost)) / w,
        };
        ready.saturating_add(delay)
    }

    /// A run took `c` nanoseconds: move the average.  Only the claim's
    /// holder calls this.
    fn count_cost(&self, c: u64) {
        let n = self.home.options().cost_window.max(1) as u64;
        let avg = self.cost.load(Ordering::Relaxed);
        self.cost.store(if avg == 0 { c.max(1) } else { ((avg * (n - 1) + c) / n).max(1) }, Ordering::Relaxed);
    }

    /// Blocked parties per nanosecond of cost, scaled: the order ready
    /// duties run in.
    fn value(&self) -> u64 {
        (self.num_blocked() << 20) / self.cost.load(Ordering::Relaxed).max(1)
    }

    fn request(&self, at: u64) {
        // Release: a run that takes the request sees what led to it.
        self.ready.fetch_min(at, Ordering::AcqRel);
        self.replan();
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
        if self.0.blocked.is_some() {
            home.pulls.fetch_sub(1, Ordering::Relaxed);
        }
        drop(reg);
        // No run starts from here on; wait for one in progress, unless it
        // is what drops the duty.
        let old = self.0.state.fetch_or(DEAD, Ordering::AcqRel);
        if old & RUNNING == 0 || Frame::runs_here(&self.0) {
            return;
        }
        // (A run never waits, so this is short.)
        while self.0.state.load(Ordering::Acquire) & RUNNING != 0 {
            std::thread::yield_now();
        }
    }
}

/// The duties in the middle of a step on this thread, innermost first
/// (a step does not suspend, so it stays on its thread).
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
    /// Run the plain backup thread at background QoS (macOS; see
    /// `plain_runner`).
    pub background_keeper: bool,
    /// What waking the backup runner for a run costs, in its decision when
    /// to run a ready duty (see the module doc).
    pub keeper_cost: Duration,
    /// How long a ready duty that no one is blocked on may wait for a
    /// worker before the backup runner runs it (so that every duty runs).
    pub idle_cap: Duration,
    /// How long background tasks run before their thread looks at the
    /// duties again, or an idle worker at the program's tasks: of the order
    /// of a wake-up.
    pub background_turn: Duration,
    /// A duty's cost is the average of its runs, the latest with a weight
    /// of one over this (at least 1).  The first run counts as the average.
    pub cost_window: u32,
}

impl DutyOptions {
    /// 100 us of searching, keeper at normal QoS, keeper cost 20 us, cap
    /// 1 ms, background turns of 20 us.
    pub const DEFAULT: DutyOptions = DutyOptions {
        wait_spin: Duration::from_micros(100),
        background_keeper: false,
        keeper_cost: Duration::from_micros(20),
        idle_cap: Duration::from_millis(1),
        background_turn: Duration::from_micros(20),
        cost_window: 8,
    };

    /// [`DEFAULT`](Self::DEFAULT), overridden by `CMPTH_WAIT_SPIN_US`,
    /// `CMPTH_DUTY_QOS=background`, `CMPTH_DUTY_KEEPER_COST_US`,
    /// `CMPTH_DUTY_CAP_US` and `CMPTH_BACKGROUND_TURN_US`.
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
        if let Some(d) = us("CMPTH_BACKGROUND_TURN_US") {
            c.background_turn = d;
        }
        if std::env::var("CMPTH_DUTY_QOS").as_deref() == Ok("background") {
            c.background_keeper = true;
        }
        c
    }
}

/// A set of duties with one backup runner, served by the idle workers of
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
    /// Where the backup runner sleeps; null until there is one.
    runner: AtomicPtr<Sleeper>,
    /// The runner is a background pool's worker (for good).
    pool_runs: AtomicBool,
    /// The background pools whose tasks idle workers run too, a list.
    roles: AtomicPtr<Role>,
    /// Idle workers that look for their tasks again and again.  On a cache
    /// line of its own: they write it whenever they start and stop, and
    /// read the rest all the time.
    watchers: CachePadded<AtomicUsize>,
    /// Number of registered duties.
    active: AtomicUsize,
    /// Number of registered duties that report who is blocked on them.
    pulls: AtomicUsize,
    /// Earliest time some duty is half due, as of its last run (a request
    /// lowers it): idle workers take the lock only after it.
    half_due: AtomicU64,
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
            runner: AtomicPtr::new(std::ptr::null_mut()),
            pool_runs: AtomicBool::new(false),
            roles: AtomicPtr::new(std::ptr::null_mut()),
            watchers: CachePadded::new(AtomicUsize::new(0)),
            active: AtomicUsize::new(0),
            pulls: AtomicUsize::new(0),
            half_due: AtomicU64::new(0),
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
    pub fn register<C: RegistryClock, D: Duty<Time = C::Time>>(&'static self, spec: impl Into<Spec<C::Time>>, duty: D) -> DutyHandle<C> {
        let Spec { first, presumed, blocked } = spec.into();
        let spec = Spec { first: first.map(C::to_ns), presumed, blocked };
        DutyHandle(self.register_ns(spec, Box::new(RunWork::<C, _>(duty, PhantomData))), PhantomData)
    }

    fn register_ns(&'static self, spec: Spec<u64>, work: Box<dyn Work>) -> Arc<Inner> {
        let inner = Arc::new(Inner {
            home: self,
            work: UnsafeCell::new(work),
            blocked: spec.blocked,
            presumed: spec.presumed,
            state: AtomicU8::new(0),
            ready: AtomicU64::new(spec.first.unwrap_or(NEVER)),
            last: AtomicU64::new(0),
            cost: AtomicU64::new(0),
            keeper_polls: AtomicU64::new(0),
            worker_polls: AtomicU64::new(0),
        });
        let mut reg = self.reg.lock().unwrap();
        reg.push(Arc::clone(&inner));
        self.active.fetch_add(1, Ordering::Relaxed);
        if inner.blocked.is_some() {
            self.pulls.fetch_add(1, Ordering::Relaxed);
        }
        if self.runner.load(Ordering::Relaxed).is_null() {
            let s: &'static Sleeper = Box::leak(Box::<CachePadded<Sleeper>>::default());
            self.runner.store(s as *const Sleeper as *mut Sleeper, Ordering::Release);
            std::thread::Builder::new().name("cmpth-duty".into()).spawn(move || self.plain_runner(s)).unwrap();
        }
        drop(reg);
        inner.replan();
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

    /// See [`DutyService::IDLE_POLLS`].
    const IDLE_POLLS: u32 = crate::traits::component::duty::IDLE_POLLS;

    /// See [`DutyService::TOUCHES_PER_PERIOD`].
    const TOUCHES_PER_PERIOD: u32 = crate::traits::component::duty::TOUCHES_PER_PERIOD;
}

impl<D: DutyDomain> DutyService for D {
    type Clock = D::Clock;
    type Handle = DutyHandle<D::Clock>;
    type Sleep = Sleep;
    type Alarm = Alarm<D::Clock>;
    const IDLE_POLLS: u32 = <D as DutyDomain>::IDLE_POLLS;
    const TOUCHES_PER_PERIOD: u32 = <D as DutyDomain>::TOUCHES_PER_PERIOD;

    fn register(spec: impl Into<Spec<TimeOf<D>>>, duty: impl Duty<Time = TimeOf<D>>) -> DutyHandle<D::Clock> {
        D::registry().register::<D::Clock, _>(spec, duty)
    }

    /// The timers are a duty of the process-wide registry, whichever the
    /// domain: its backup runner and the workers that serve it fire them.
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
/// serves them, or a benchmark).  The backup runner and other pools
/// still run them.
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

/// Run `d`, claimed by the caller, and plan its next run.  A request made
/// before the run starts is cleared with the plan: the run satisfies it.
/// One made during the run stays.  If the run panics (the panic hook has
/// reported it), the duty is dead: its runner may be the backup or an
/// unrelated task's worker, so the panic goes no further.
fn run(d: &Inner, backup: bool) {
    d.ready.swap(NEVER, Ordering::AcqRel);
    let t0 = now_ns();
    let step = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut f = Frame { duty: d, outer: std::ptr::null() };
        f.outer = Frame::swap(&f);
        struct Leave(*const Frame);
        impl Drop for Leave {
            fn drop(&mut self) {
                Frame::swap(self.0);
            }
        }
        let _leave = Leave(f.outer);
        // SAFETY: the caller holds the claim.
        unsafe { &mut *d.work.get() }.step(t0)
    }));
    let t1 = now_ns();
    let c = t1.saturating_sub(t0);
    d.count_cost(c);
    match step {
        Ok(next) => {
            d.last.store(t1, Ordering::Relaxed);
            if let Some(t) = next {
                d.ready.fetch_min(t, Ordering::AcqRel);
            }
        }
        Err(_) => {
            d.state.fetch_or(DEAD, Ordering::Relaxed);
        }
    }
    let c = if backup { &d.keeper_polls } else { &d.worker_polls };
    c.fetch_add(1, Ordering::Relaxed);
}

/// Run `ready`, found ready a moment ago, most valuable first.
fn run_all(ready: &mut [Arc<Inner>], backup: bool) {
    if ready.len() > 1 {
        ready.sort_by_cached_key(|d| Reverse(d.value()));
    }
    for d in ready {
        // Another runner may have been faster.
        if !d.claim() {
            continue;
        }
        if now_ns() >= if backup { d.due() } else { d.ready() } {
            run(d, backup);
        }
        d.release();
    }
}

/// The one place a thread that is the backup for something sleeps.
pub(crate) struct Sleeper {
    /// When it plans to wake up; `NEVER` also while it works out the plan.
    planned: AtomicU64,
    /// Bumped by whoever wakes it.  (A word of its own to wait on, not a
    /// thread's `park`: on macOS `park_timeout` sleeps 1.5 times as long as
    /// asked, a wait on a word 1.3 times.)
    wakes: AtomicU32,
}

impl Default for Sleeper {
    fn default() -> Self {
        Sleeper { planned: AtomicU64::new(NEVER), wakes: AtomicU32::new(0) }
    }
}

impl Sleeper {
    /// Make it look at the latest at `at`.  The caller has published what
    /// there is to see.
    pub(crate) fn wake_by(&self, at: u64) {
        // Pairs with the one in `round`: either it sees what we published,
        // or we see its plan.
        fence(Ordering::SeqCst);
        // (Its plan is lowered too: awake, it only looks at that.)
        if at < self.planned.load(Ordering::Relaxed) && at < self.planned.fetch_min(at, Ordering::Relaxed) {
            self.wakes.fetch_add(1, Ordering::Release);
            futex::wake(&self.wakes, false);
        }
    }

    /// One round: run `tasks` (for a bounded time; whether some may be
    /// left), then the due duties of `reg` if this is its backup runner,
    /// then sleep until there is something to do.
    pub(crate) fn round(&self, reg: Option<&'static DutyRegistry>, tasks: impl FnOnce() -> bool) {
        // Read first: whoever lowers the plan from here on changes it.
        let wakes = self.wakes.load(Ordering::Acquire);
        self.planned.store(NEVER, Ordering::Relaxed);
        fence(Ordering::SeqCst);
        let more = tasks();
        let mut ready = Vec::new();
        let mut next = NEVER;
        if let Some(reg) = reg.filter(|r| r.is_runner(self)) {
            let list = reg.reg.lock().unwrap();
            let now = now_ns();
            for d in list.iter() {
                if d.left_out() {
                    // Runs now, and has no next time yet.  Planned as if
                    // ready now, so that its runner need not wake us.
                    if d.state.load(Ordering::Relaxed) & DEAD == 0 {
                        next = next.min(now.saturating_add(ns(reg.options().idle_cap)));
                    }
                    continue;
                }
                let due = d.due();
                if now >= due {
                    ready.push(Arc::clone(d));
                } else {
                    next = next.min(due);
                }
            }
        }
        let busy = more || !ready.is_empty();
        // Something came up while we planned: plan again.
        let again = self.planned.swap(if busy { 0 } else { next }, Ordering::AcqRel) != NEVER;
        run_all(&mut ready, true);
        if busy || again {
            return;
        }
        if next == NEVER {
            // (After a `wake_by` since the plan this returns at once.)
            futex::wait(&self.wakes, wakes);
        } else {
            futex::wait_timeout(&self.wakes, wakes, Duration::from_nanos(next.saturating_sub(now_ns())));
        }
    }
}

/// Names a pool: the address of its `finished`; null if not known.
pub type PoolId = *const AtomicBool;

/// The part of a background pool's worker, which one thread plays at a
/// time: the pool's own, or an idle worker of the program for a turn.
pub(crate) struct Role {
    taken: AtomicBool,
    /// Tasks may be waiting that no one is about to run.
    waiting: AtomicBool,
    /// One turn, with the role held, which it gives back; an idle worker of
    /// the given pool calls it.
    turn: fn(PoolId),
    /// Whose idle workers may play it.
    home: Option<&'static DutyRegistry>,
    next: AtomicPtr<Role>,
    own: &'static Sleeper,
}

impl Role {
    /// Held at first, by the pool's thread.
    pub(crate) fn new(own: &'static Sleeper, home: Option<&'static DutyRegistry>, turn: fn(PoolId)) -> Role {
        Role { taken: AtomicBool::new(true), waiting: AtomicBool::new(false), turn, home, next: AtomicPtr::new(std::ptr::null_mut()), own }
    }

    /// A task was queued.
    pub(crate) fn task_queued(&self) {
        self.waiting.store(true, Ordering::SeqCst);
        self.offer();
    }

    /// There may be waiting tasks: wake the pool's thread, unless an idle
    /// worker is watching, which takes them or wakes it when it stops.
    fn offer(&self) {
        if self.home.is_none_or(|r| r.watchers.load(Ordering::SeqCst) == 0) {
            self.own.wake_by(0);
        }
    }

    /// Whoever takes it looks for all tasks queued so far.  One who fails
    /// may rely on the holder: it looks again in [`give_back`](Self::give_back).
    pub(crate) fn take(&self) -> bool {
        if self.taken.swap(true, Ordering::SeqCst) {
            return false;
        }
        self.waiting.store(false, Ordering::SeqCst);
        true
    }

    pub(crate) fn give_back(&self, more: bool) {
        if more {
            self.waiting.store(true, Ordering::SeqCst);
        }
        self.taken.store(false, Ordering::SeqCst);
        if self.waiting.load(Ordering::SeqCst) {
            self.offer();
        }
    }

    #[inline]
    fn help(&self, by: PoolId) {
        if self.waiting.load(Ordering::Relaxed) && !self.taken.load(Ordering::Relaxed) && self.take() {
            (self.turn)(by);
        }
    }
}

impl DutyRegistry {
    #[inline]
    fn each_role(&self, f: impl Fn(&Role)) {
        let mut p = self.roles.load(Ordering::Acquire);
        // SAFETY: roles live forever, and `next` is set before they are listed.
        while let Some(r) = unsafe { p.as_ref() } {
            f(r);
            p = r.next.load(Ordering::Relaxed);
        }
    }

    /// Let idle workers play `r`, before any task is queued for it.
    pub(crate) fn add_role(&self, r: &'static Role) {
        let _g = self.reg.lock().unwrap();
        r.next.store(self.roles.load(Ordering::Relaxed), Ordering::Relaxed);
        self.roles.store(r as *const Role as *mut Role, Ordering::Release);
    }

    /// An idle worker starts looking for background tasks at every
    /// [`run_idle`](Self::run_idle).  False, and nothing is counted, while
    /// there is no background pool.
    #[inline]
    pub(crate) fn watch(&self) -> bool {
        if self.roles.load(Ordering::Relaxed).is_null() {
            return false;
        }
        self.watchers.fetch_add(1, Ordering::SeqCst);
        true
    }

    /// It stops, after a [`watch`](Self::watch) that returned true.
    pub(crate) fn unwatch(&self) {
        self.watchers.fetch_sub(1, Ordering::SeqCst);
        self.each_role(|r| {
            if r.waiting.load(Ordering::SeqCst) {
                r.offer();
            }
        });
    }

    /// Before looking at the duties to work out `half_due`: a lowering this
    /// overwrites is one whose cause (a request) the caller then sees; a
    /// later one stays.
    fn reset_half_due(&self) {
        self.half_due.swap(NEVER, Ordering::AcqRel);
        fence(Ordering::SeqCst);
    }

    fn lower_half_due(&self, to: u64) {
        self.half_due.fetch_min(to, Ordering::Release);
    }

    fn is_runner(&self, s: &Sleeper) -> bool {
        std::ptr::eq(self.runner.load(Ordering::Acquire), s)
    }

    fn wake_runner_by(&self, at: u64) {
        // Pairs with `take_over`: either the new runner's first look sees
        // what the caller published, or we see the new runner.
        fence(Ordering::SeqCst);
        // SAFETY: sleepers live forever.
        if let Some(s) = unsafe { self.runner.load(Ordering::Acquire).as_ref() } {
            s.wake_by(at);
        }
    }

    /// Make `s`, of a thread that lives forever, the backup runner unless
    /// another such thread is.
    pub(crate) fn take_over(&self, s: &'static Sleeper) {
        let _g = self.reg.lock().unwrap();
        let old = self.runner.load(Ordering::Relaxed);
        if self.pool_runs.swap(true, Ordering::Relaxed) {
            return;
        }
        // SAFETY: as above.
        let old = unsafe { old.as_ref() };
        self.runner.store(s as *const Sleeper as *mut Sleeper, Ordering::SeqCst);
        if let Some(old) = old {
            old.wake_by(0);
        }
    }

    /// The backup runner while no background pool serves this registry.
    fn plain_runner(&'static self, s: &'static Sleeper) {
        // `background_keeper` (`CMPTH_DUTY_QOS=background`) runs it at
        // background QoS.  macOS then coalesces its timers: a 20 us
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
        precise_sleeps();
        while self.is_runner(s) {
            s.round(Some(self), || false);
        }
    }

    // --- for idle policies (through `IdleCx`) ----------------------------

    /// Run the duties that are half due.  Idle policies call it where they
    /// already do something slow (yield the thread, or before sleeping).
    /// Never inlined: inlined into `SpinIdle`'s loop, the rarely taken
    /// check alone made a one-worker fork-join fib 4.5 % slower.
    #[inline(never)]
    pub fn run_idle(&self) {
        self.idle_round(std::ptr::null());
    }

    /// [`run_idle`](Self::run_idle) for a pool whose workers can change their
    /// threads ([`SwitchingThreads`](crate::SwitchingThreads)).
    #[inline(never)]
    pub(crate) fn run_idle_by(&self, by: PoolId) {
        self.idle_round(by);
    }

    #[inline(always)]
    fn idle_round(&self, by: PoolId) {
        if self.active.load(Ordering::Relaxed) != 0 {
            self.idle_slow();
        }
        self.each_role(|r| r.help(by));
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
        // The ready ones; seldom more than a few.
        let mut ready: Vec<Arc<Inner>> = Vec::new();
        let mut half_due = NEVER;
        self.reset_half_due();
        for d in reg.iter().filter(|d| !d.left_out()) {
            let t = d.ready();
            if now >= t {
                ready.push(Arc::clone(d));
            } else {
                half_due = half_due.min(t);
            }
        }
        // We run the first now; other idle workers may take the rest.
        self.lower_half_due(if ready.len() > 1 { now } else { half_due });
        drop(reg);
        run_all(&mut ready, false);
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
}

// ---------------------------------------------------------------------------
// Alarms and timers
// ---------------------------------------------------------------------------

/// What an [`Alarm`], its ringers and the timers share.
struct AlarmCell {
    m: Mutex<CellState>,
}

struct CellState {
    /// Rung since the last wait that a ring ended.
    rung: bool,
    /// The task that waits.
    waker: Option<Waker>,
    /// The time it waits for.
    at: u64,
    /// The time of the earliest entry in the timers that stands for this
    /// cell (others are stale); at most `at` while a task waits.
    entry: u64,
}

impl AlarmCell {
    fn new() -> Arc<Self> {
        Arc::new(AlarmCell { m: Mutex::new(CellState { rung: false, waker: None, at: NEVER, entry: NEVER }) })
    }

    fn ring(&self) {
        let w = {
            let mut g = self.m.lock().unwrap();
            g.rung = true;
            g.waker.take()
        };
        if let Some(w) = w {
            w.wake();
        }
    }

    /// One poll of a wait until `at` or a ring.
    fn poll(self: &Arc<Self>, at: u64, cx: &mut Context<'_>) -> Poll<()> {
        let mut g = self.m.lock().unwrap();
        let rung = std::mem::take(&mut g.rung);
        if rung || (at != NEVER && now_ns() >= at) {
            g.waker = None;
            g.at = NEVER;
            return Poll::Ready(());
        }
        if !g.waker.as_ref().is_some_and(|w| w.will_wake(cx.waker())) {
            g.waker = Some(cx.waker().clone());
        }
        g.at = at;
        let new_entry = at < g.entry;
        if new_entry {
            g.entry = at;
        }
        drop(g);
        if new_entry {
            timers().push(at, Arc::clone(self));
        }
        Poll::Pending
    }

    /// The task stopped waiting: never wake it (its waker may outlive it).
    fn leave(&self) {
        let mut g = self.m.lock().unwrap();
        g.waker = None;
        g.at = NEVER;
    }
}

struct TimerEntry(u64, Arc<AlarmCell>);

impl PartialEq for TimerEntry {
    fn eq(&self, o: &Self) -> bool {
        self.0 == o.0
    }
}
impl Eq for TimerEntry {}
impl PartialOrd for TimerEntry {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for TimerEntry {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.cmp(&o.0)
    }
}

/// Every alarm's time, in one heap behind one duty.
struct Timers {
    heap: Mutex<BinaryHeap<Reverse<TimerEntry>>>,
    duty: Arc<Inner>,
}

static TIMERS: OnceLock<Timers> = OnceLock::new();

/// (Its duty is never dropped: the timers live as long as the process.)
fn timers() -> &'static Timers {
    TIMERS.get_or_init(|| Timers {
        heap: Mutex::new(BinaryHeap::new()),
        // A task waits for every timer.
        duty: DutyRegistry::global().register_ns(Spec { first: None, presumed: 1, blocked: None }, Box::new(TimerWork)),
    })
}

struct TimerWork;

impl Work for TimerWork {
    fn step(&mut self, now: u64) -> Option<u64> {
        TIMERS.get().and_then(|t| t.fire(now))
    }
}

impl Timers {
    fn push(&self, at: u64, c: Arc<AlarmCell>) {
        let first = {
            let mut h = self.heap.lock().unwrap();
            let first = h.peek().is_none_or(|e| at < e.0.0);
            h.push(Reverse(TimerEntry(at, c)));
            first
        };
        // (Otherwise the duty is planned for an earlier entry, and plans
        // for this one from there.)
        if first {
            self.duty.request(at);
        }
    }

    /// Wake whoever waits for a time up to `now`; the earliest time left.
    fn fire(&self, now: u64) -> Option<u64> {
        let mut due = Vec::new();
        {
            let mut h = self.heap.lock().unwrap();
            while h.peek().is_some_and(|e| e.0.0 <= now) {
                due.push(h.pop().unwrap().0);
            }
        }
        let mut again = Vec::new();
        for TimerEntry(t, c) in due {
            let mut g = c.m.lock().unwrap();
            if g.entry != t {
                continue;
            }
            g.entry = NEVER;
            if g.at <= now {
                g.at = NEVER;
                let w = g.waker.take();
                drop(g);
                if let Some(w) = w {
                    w.wake();
                }
            } else if g.at != NEVER {
                // It waits for a later time since.
                let at = g.at;
                g.entry = at;
                drop(g);
                again.push(Reverse(TimerEntry(at, c)));
            }
        }
        let mut h = self.heap.lock().unwrap();
        h.extend(again);
        h.peek().map(|e| e.0.0)
    }
}

/// The [`AlarmLike`] of every [`DutyDomain`], on clock `C`.
pub struct Alarm<C = StdClock>(Arc<AlarmCell>, PhantomData<fn() -> C>);

/// Rings an [`Alarm`].
#[derive(Clone)]
pub struct AlarmRinger(Arc<AlarmCell>);

impl AlarmRingerLike for AlarmRinger {
    #[inline]
    fn ring(&self) {
        self.0.ring();
    }
}

impl<C: RegistryClock> AlarmLike for Alarm<C> {
    type Time = C::Time;
    type Ringer = AlarmRinger;

    fn new() -> Self {
        Alarm(AlarmCell::new(), PhantomData)
    }

    fn wait(&mut self, at: Option<C::Time>) -> impl Future<Output = ()> + Send + '_ {
        AlarmWait { cell: &self.0, at: at.map_or(NEVER, C::to_ns) }
    }

    fn ringer(&self) -> AlarmRinger {
        AlarmRinger(Arc::clone(&self.0))
    }
}

struct AlarmWait<'a> {
    cell: &'a Arc<AlarmCell>,
    at: u64,
}

impl Future for AlarmWait<'_> {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        self.cell.poll(self.at, cx)
    }
}

impl Drop for AlarmWait<'_> {
    fn drop(&mut self) {
        self.cell.leave();
    }
}

/// A future that resolves at a given time (see [`DutyService::sleep`]): an
/// alarm nobody rings.
pub struct Sleep {
    at: u64,
    cell: Option<Arc<AlarmCell>>,
}

/// Sleep for `d`: on a ULT (through `block_on`) or in a stackless task,
/// the task suspends and its worker may run others or park; an idle worker
/// or the backup runner wakes it.  Precision is tens of microseconds.
fn sleep(d: Duration) -> Sleep {
    Sleep { at: now_ns().saturating_add(ns(d)), cell: None }
}

impl Future for Sleep {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let this = self.get_mut();
        this.cell.get_or_insert_with(AlarmCell::new).poll(this.at, cx)
    }
}

impl Drop for Sleep {
    fn drop(&mut self) {
        if let Some(c) = &self.cell {
            c.leave();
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

/// Let the calling thread's timed sleeps end as close to their time as the
/// OS can.  Linux adds up to 50 us otherwise, more than most delays here.
pub(crate) fn precise_sleeps() {
    // In nanoseconds; 0 would mean the default.
    #[cfg(target_os = "linux")]
    unsafe {
        libc::prctl(libc::PR_SET_TIMERSLACK, 1 as libc::c_ulong)
    };
}
