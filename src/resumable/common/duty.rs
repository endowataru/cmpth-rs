//! The standard [`DutyService`]: duties in a [`DutyRegistry`], run by idle
//! workers and a keeper thread.
//!
//! A duty becomes runnable at the time its last poll (or a request) named.
//! From then on it is run, cheapest first, by:
//!
//! 1. a worker that loses nothing by it: an idle worker, at the points
//!    where its idle policy already does something slow (yields its
//!    thread, or goes to sleep), or a task's `yield_now`; the duties ready
//!    there run in order of value, the parties blocked on each (its
//!    waiters and [`DutyWaitHint::blocked_hint`]) per nanosecond of its
//!    measured cost;
//! 2. the keeper, a thread asleep until a ready duty is worth waking it:
//!    when the parties blocked on it, times the time it has been ready,
//!    exceed its cost plus the keeper's ([`DutyOptions::keeper_cost`]),
//!    or, with no one blocked, after [`DutyOptions::idle_cap`].
//!
//! A duty registered [`DutyPlace::Keeper`] (transitional: a poll that may
//! block) only runs on the keeper.
//!
//! Busy workers never check, and neither does a worker between two tasks
//! (fork-join code hits the idle loop between tasks): the scheduler's paths
//! are unchanged up to the policy's yield, where a process without duties
//! pays one relaxed load.  All polls run under one lock, so a dropped
//! [`Duty`] is never polled again, and one duty's polls never overlap.
//!
//! Times inside are nanoseconds since the first use; a [`RegistryClock`]
//! converts its own times to that scale.
//!
//! Every [`DutyDomain`] is a [`DutyService`]: it registers duties in its
//! registry, and the idle workers of a system whose `Duties` it is serve
//! that registry.  [`GlobalDuties`] (the default) uses the process-wide
//! one, a domain of one's own a `static` registry, and [`NoDuties`] the
//! process-wide one without serving it.

use std::cell::UnsafeCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::future::Future;
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use crate::traits::{DutyClock, DutyHandleLike, DutyPlace, DutyRequesterLike, DutyService, DutyStats, DutyWaitHint, TimeOf};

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

type PollFn = Box<dyn FnMut(u64) -> Option<u64> + Send>;

struct Inner {
    home: &'static DutyRegistry,
    /// Called only under the registry's lock.
    poll: UnsafeCell<PollFn>,
    place: DutyPlace,
    /// When it becomes runnable; `NEVER` if not planned.
    ready: AtomicU64,
    /// Waiting tasks, counted here so the registry's total stays right
    /// whatever is dropped first.
    waiters: AtomicUsize,
    /// Parties outside this process's tasks blocked on it.
    hint: AtomicU32,
    /// Moving average of a poll's cost, nanoseconds.
    cost: AtomicU64,
    keeper_polls: AtomicU64,
    worker_polls: AtomicU64,
}

// SAFETY: `poll` is only touched under the registry's lock.
unsafe impl Sync for Inner {}

impl Inner {
    /// Parties blocked until it runs.
    fn blocked(&self) -> u64 {
        self.waiters.load(Ordering::Relaxed) as u64 + u64::from(self.hint.load(Ordering::Relaxed))
    }

    /// When the keeper should run it: once the blocked parties' lost time
    /// since it became ready exceeds the poll's and the keeper's cost.
    fn due(&self) -> u64 {
        let ready = self.ready.load(Ordering::Relaxed);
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
        self.ready.load(Ordering::Relaxed)
    }

    /// Blocked parties per nanosecond of cost, scaled: the order idle
    /// workers run ready duties in.
    fn value(&self) -> u64 {
        (self.blocked() << 20) / self.cost.load(Ordering::Relaxed).max(1)
    }

    fn request(&self, at: u64) {
        self.ready.fetch_min(at, Ordering::Relaxed);
        replan(self);
    }

    fn waiter_came(&self) {
        self.waiters.fetch_add(1, Ordering::Relaxed);
        self.home.waiters.fetch_add(1, Ordering::Relaxed);
    }

    fn waiter_left(&self) {
        self.waiters.fetch_sub(1, Ordering::Relaxed);
        self.home.waiters.fetch_sub(1, Ordering::Relaxed);
    }
}

/// A registered duty of a [`DutyRegistry`]; dropping it unregisters it.
pub struct Duty<C = StdClock>(Arc<Inner>, PhantomData<fn() -> C>);

/// See [`DutyHandleLike::requester`].
pub struct DutyRequester<C = StdClock>(Arc<Inner>, PhantomData<fn() -> C>);

impl<C> Clone for DutyRequester<C> {
    fn clone(&self) -> Self {
        DutyRequester(Arc::clone(&self.0), PhantomData)
    }
}

impl<C: RegistryClock> DutyWaitHint for Duty<C> {
    fn waiter_came(&self) {
        self.0.waiter_came();
    }

    fn waiter_left(&self) {
        self.0.waiter_left();
    }

    fn blocked_hint(&self, n: u32) {
        self.0.hint.store(n, Ordering::Relaxed);
        replan(&self.0);
    }
}

impl<C: RegistryClock> DutyWaitHint for DutyRequester<C> {
    fn waiter_came(&self) {
        self.0.waiter_came();
    }

    fn waiter_left(&self) {
        self.0.waiter_left();
    }

    fn blocked_hint(&self, n: u32) {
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

impl<C: RegistryClock> DutyHandleLike for Duty<C> {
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

impl<C> Drop for Duty<C> {
    fn drop(&mut self) {
        let home = self.0.home;
        let mut reg = home.reg.lock().unwrap();
        reg.retain(|d| !Arc::ptr_eq(d, &self.0));
        home.active.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Settings of a [`DutyRegistry`].
#[derive(Clone, Copy, Debug)]
pub struct DutyOptions {
    /// How long an idle worker searches (running the duties) before it
    /// parks while some task waits on a duty (see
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
    /// 0: the keeper sleeps until a duty is worth waking it.  Otherwise,
    /// while some duty becomes ready within this time, the keeper stays
    /// awake, yielding its CPU in a loop, and runs ready duties as an idle
    /// worker would, at once: a progress thread's way, latency bought with
    /// a CPU the OS shares with the workers.
    pub keeper_spin: Duration,
}

impl DutyOptions {
    /// 100 us of searching, keeper at normal QoS, keeper cost 20 us, cap
    /// 1 ms, keeper asleep between runs.
    pub const DEFAULT: DutyOptions = DutyOptions {
        wait_spin: Duration::from_micros(100),
        background_keeper: false,
        keeper_cost: Duration::from_micros(20),
        idle_cap: Duration::from_millis(1),
        keeper_spin: Duration::ZERO,
    };

    /// [`DEFAULT`](Self::DEFAULT), overridden by `CMPTH_WAIT_SPIN_US`,
    /// `CMPTH_DUTY_QOS=background`, `CMPTH_DUTY_KEEPER_COST_US`,
    /// `CMPTH_DUTY_CAP_US` and `CMPTH_DUTY_KEEPER_SPIN_US`.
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
        if let Some(d) = us("CMPTH_DUTY_KEEPER_SPIN_US") {
            c.keeper_spin = d;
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
/// use cmpth::{DutyOptions, DutyDomain, DutyPlace, DutyRegistry, DutyService, StdClock};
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
/// let d = MyDuties::duty(Duration::from_millis(1), Duration::from_millis(8), DutyPlace::Keeper, || false);
/// drop(d);
/// ```
pub struct DutyRegistry {
    reg: Mutex<Vec<Arc<Inner>>>,
    keeper: OnceLock<std::thread::Thread>,
    /// Number of registered duties.
    active: AtomicUsize,
    /// Number of registered waiters, all duties together.
    waiters: AtomicUsize,
    /// Earliest time some duty is half due, as of its last poll (touches
    /// only make it later; a new waiter or deadline lowers it): idle
    /// workers take the lock only after it.
    half_due: AtomicU64,
    /// When the keeper plans to wake up.
    planned: AtomicU64,
    /// A parked worker keeps the [`DutyPlace::Anywhere`] duties' due times
    /// (see [`park_timeout`](Self::park_timeout)) ...
    timed: AtomicBool,
    /// ... and wakes up at this time.
    timed_until: AtomicU64,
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
            waiters: AtomicUsize::new(0),
            half_due: AtomicU64::new(0),
            planned: AtomicU64::new(NEVER),
            timed: AtomicBool::new(false),
            timed_until: AtomicU64::new(NEVER),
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
    pub fn register<C: RegistryClock>(
        &'static self,
        first: Option<C::Time>,
        place: DutyPlace,
        mut poll: impl FnMut(C::Time) -> Option<C::Time> + Send + 'static,
    ) -> Duty<C> {
        let first = first.map(C::to_ns);
        let f: PollFn = Box::new(move |now| poll(C::from_ns(now)).map(C::to_ns));
        Duty(self.register_ns(first, place, f), PhantomData)
    }

    fn register_ns(&'static self, first: Option<u64>, place: DutyPlace, poll: PollFn) -> Arc<Inner> {
        let ready = first.unwrap_or(NEVER);
        let inner = Arc::new(Inner {
            home: self,
            poll: UnsafeCell::new(poll),
            place,
            ready: AtomicU64::new(ready),
            waiters: AtomicUsize::new(0),
            hint: AtomicU32::new(0),
            cost: AtomicU64::new(1000),
            keeper_polls: AtomicU64::new(0),
            worker_polls: AtomicU64::new(0),
        });
        self.reg.lock().unwrap().push(Arc::clone(&inner));
        self.active.fetch_add(1, Ordering::Relaxed);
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

impl<D: DutyDomain> DutyService for D {
    type Clock = D::Clock;
    type Handle = Duty<D::Clock>;
    type Sleep = Sleep;

    fn register(
        first: Option<TimeOf<D>>,
        place: DutyPlace,
        poll: impl FnMut(TimeOf<D>) -> Option<TimeOf<D>> + Send + 'static,
    ) -> Duty<D::Clock> {
        D::registry().register::<D::Clock>(first, place, poll)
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

fn ns(d: Duration) -> u64 {
    d.as_nanos().min(NEVER as u128 - 1) as u64
}

/// `i` may be due earlier than planned: tell idle workers and the keeper.
fn replan(i: &Inner) {
    let r = i.home;
    if i.place == DutyPlace::Anywhere {
        r.half_due.fetch_min(i.half_due(), Ordering::Relaxed);
    }
    // A parked worker's deadline only moves when it wakes: the keeper
    // covers anything earlier.  The fence pairs with the keeper's: either
    // it sees our due time or we see its plan.
    std::sync::atomic::fence(Ordering::SeqCst);
    if i.due() < r.planned.load(Ordering::Relaxed) {
        if let Some(k) = r.keeper.get() {
            k.unpark();
        }
    }
}

/// Run `d`'s poll (registry lock held) and plan its next run.  A request
/// made before the poll starts is cleared with the plan: the poll
/// satisfies it.  One made during the poll stays.
fn run(d: &Inner, by_keeper: bool) {
    d.ready.store(NEVER, Ordering::Relaxed);
    let t0 = now_ns();
    // SAFETY: under the registry's lock.
    let next = unsafe { (*d.poll.get())(t0) };
    let c = now_ns().saturating_sub(t0);
    let avg = d.cost.load(Ordering::Relaxed);
    d.cost.store((avg * 7 + c) / 8, Ordering::Relaxed);
    if let Some(t) = next {
        d.ready.fetch_min(t, Ordering::Relaxed);
    }
    let c = if by_keeper { &d.keeper_polls } else { &d.worker_polls };
    c.fetch_add(1, Ordering::Relaxed);
}

impl DutyRegistry {
    fn update_half_due(&self, duties: &[Arc<Inner>]) {
        let h = duties.iter().filter(|d| d.place == DutyPlace::Anywhere).map(|d| d.half_due()).min().unwrap_or(NEVER);
        self.half_due.store(h, Ordering::Relaxed);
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
        let spin = ns(self.options().keeper_spin);
        loop {
            // Until the plan below is stored, any replan unparks us.  The
            // fence pairs with `replan`'s: either it sees this or we see the
            // due time it stored.
            self.planned.store(NEVER, Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::SeqCst);
            let (next, half) = {
                let reg = self.reg.lock().unwrap();
                let now = now_ns();
                // Due times of the duties only the keeper runs, and of the
                // others, which a timed parked worker may cover.  A
                // spinning keeper costs nothing more to run a duty: it
                // runs the others when they are ready, as idle workers do.
                let (mut mine, mut any, mut half) = (NEVER, NEVER, NEVER);
                for d in reg.iter() {
                    let at = |d: &Inner| if spin != 0 && d.place == DutyPlace::Anywhere { d.half_due() } else { d.due() };
                    let mut due = at(d);
                    if now >= due {
                        run(d, true);
                        due = at(d);
                    }
                    match d.place {
                        DutyPlace::Keeper => mine = mine.min(due),
                        DutyPlace::Anywhere => {
                            any = any.min(d.due());
                            half = half.min(d.half_due());
                        }
                    }
                }
                self.update_half_due(&reg);
                let until = self.timed_until.load(Ordering::Relaxed);
                if self.timed.load(Ordering::Acquire) && any >= until && until != NEVER {
                    // Covered: look again only if the worker fails to renew.
                    any = until.saturating_add(TIMED_SLACK);
                }
                let next = mine.min(any);
                self.planned.store(next, Ordering::Relaxed);
                (next, mine.min(half))
            };
            if spin != 0 && half.saturating_sub(now_ns()) <= spin {
                // Stay awake until something is ready (a request lowers
                // `half_due`) or the plan is due.
                loop {
                    std::thread::yield_now();
                    let now = now_ns();
                    if now >= half.min(next) || now >= self.half_due.load(Ordering::Relaxed) {
                        break;
                    }
                }
                continue;
            }
            // A replan between the store above and the park unparks us
            // first, and `park` then returns at once.
            if next == NEVER {
                std::thread::park();
            } else {
                std::thread::park_timeout(Duration::from_nanos(next.saturating_sub(now_ns()).max(1000)));
            }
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
        if now < self.half_due.load(Ordering::Relaxed) {
            return;
        }
        let Ok(reg) = self.reg.try_lock() else { return };
        // The ready ones, most valuable first; seldom more than a few.
        let mut ready: Vec<&Arc<Inner>> = reg.iter().filter(|d| d.place == DutyPlace::Anywhere && now >= d.half_due()).collect();
        if ready.len() > 1 {
            ready.sort_by_key(|d| std::cmp::Reverse(d.value()));
        }
        for d in ready {
            run(d, false);
        }
        self.update_half_due(&reg);
    }

    /// How long an idle worker searches (running the duties) before it
    /// parks while some task waits on a duty: what it waits for may need
    /// this process's progress, or arrive soon.  0 without waiters, else
    /// [`DutyOptions::wait_spin`] (100 us by default).  Measured with a
    /// transport whose one-sided operations need the target's progress (4
    /// processes, medians of 7, time / energy): a barrier-bound loop 0.191
    /// s / 4.24 J spinning, 0.318 / 5.02 parked at once, 0.224 / 4.08 at
    /// 100 us, 0.223 / 4.12 at 500 us; a dynamically scheduled loop with
    /// idle workers 0.091 s / 8.6 J spinning, 0.092 / 4.4, 0.090 / 5.2,
    /// 0.091 / 5.7.
    #[inline(never)]
    pub fn wait_spin_ns(&self) -> u64 {
        if self.waiters.load(Ordering::Relaxed) == 0 {
            return 0;
        }
        ns(self.options().wait_spin)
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
        let next = reg.iter().filter(|d| d.place == DutyPlace::Anywhere).map(|d| d.due()).min().unwrap_or(NEVER);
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
        let d = DutyRegistry::global().register_ns(None, DutyPlace::Anywhere, Box::new(fire_timers));
        d.hint.store(1, Ordering::Relaxed);
        d
    });
    t
}

/// The timer duty's poll: wake every sleeper whose time has come; the next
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
