//! Idle policies ([`IdlePolicy`]) and the context the worker loop gives
//! them ([`IdleCx`]).

use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering, fence};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::resumable::common::duty::DutyDomain;
pub use crate::traits::component::idle::{IdleContext, IdleDuties, IdlePolicy};
use crate::resumable::common::observe::SchedObserver;
use crate::resumable::common::system::WorkerSystem;
use crate::traits::stackful::SpawnableStackfulTaskSystem;

/// The context the worker loop gives its idle policy: the system's duties
/// ([`WorkerSystem::Duties`]) and observer ([`WorkerSystem::Observe`]),
/// and its base system's yield.
pub struct IdleCx<'a, S: WorkerSystem> {
    me: usize,
    retry: bool,
    finished: &'a AtomicBool,
    _s: PhantomData<fn() -> S>,
}

impl<'a, S: WorkerSystem> IdleCx<'a, S> {
    #[inline(always)]
    pub(crate) fn new(me: usize, retry: bool, finished: &'a AtomicBool) -> Self {
        IdleCx { me, retry, finished, _s: PhantomData }
    }
}

impl<S: WorkerSystem> IdleContext for IdleCx<'_, S> {
    type Duties = S::Duties;

    #[inline(always)]
    fn worker(&self) -> usize {
        self.me
    }

    #[inline(always)]
    fn retry(&self) -> bool {
        self.retry
    }

    #[inline(always)]
    fn finished(&self) -> &AtomicBool {
        self.finished
    }

    #[inline(always)]
    fn yield_now(&self) {
        <S::Base as SpawnableStackfulTaskSystem>::yield_now();
    }

    #[inline(always)]
    fn parking(&self) {
        <S::Observe as SchedObserver>::park(self.me);
    }

    #[inline(always)]
    fn woke(&self) {
        <S::Observe as SchedObserver>::unpark(self.me);
    }
}

/// A domain's idle workers serve [`DutyDomain::served`].
impl<D: DutyDomain> IdleDuties for D {
    #[inline(always)]
    fn run_idle() {
        if let Some(r) = D::served() {
            r.run_idle();
        }
    }

    #[inline(always)]
    fn wait_spin_ns() -> u64 {
        D::served().map_or(0, |r| r.wait_spin_ns())
    }

    #[inline(always)]
    fn park_timeout(timed: &mut bool) -> Option<Duration> {
        D::served().and_then(|r| r.park_timeout(timed))
    }

    #[inline(always)]
    fn idle_done(timed: &mut bool) {
        match D::served() {
            Some(r) => r.idle_done(timed),
            None => *timed = false,
        }
    }

    #[inline(always)]
    fn release_timed() {
        if let Some(r) = D::served() {
            r.release_timed();
        }
    }
}

/// `cx` with [`retry`](IdleContext::retry) false, for a policy built on
/// another.
struct NoRetry<'a, C>(&'a C);

impl<C: IdleContext> IdleContext for NoRetry<'_, C> {
    type Duties = C::Duties;

    #[inline(always)]
    fn worker(&self) -> usize {
        self.0.worker()
    }

    #[inline(always)]
    fn retry(&self) -> bool {
        false
    }

    #[inline(always)]
    fn finished(&self) -> &AtomicBool {
        self.0.finished()
    }

    #[inline(always)]
    fn yield_now(&self) {
        self.0.yield_now();
    }

    #[inline(always)]
    fn parking(&self) {
        self.0.parking();
    }

    #[inline(always)]
    fn woke(&self) {
        self.0.woke();
    }
}

// ---------------------------------------------------------------------------
// IdleConfig
// ---------------------------------------------------------------------------

/// The parts and numbers of the standard idle policies.  A *round* is one
/// search that found nothing.  Implement it on a marker type with
/// [`impl_with_defaults!`](crate::impl_with_defaults), giving only what
/// differs, and name that in the policy:
///
/// ```
/// use cmpth::{HalfCap, SearchIdle};
///
/// struct EagerSearch;
///
/// cmpth::impl_with_defaults! {
///     impl cmpth::IdleConfig for EagerSearch {
///         type Cap = HalfCap;
///         const SEARCH_FACTOR: u32 = 4;
///     }
/// }
///
/// type Idle = SearchIdle<EagerSearch>;
/// ```
pub trait IdleConfig: 'static {
    /// [`ParkIdle`], [`SearchIdle`]: how a parked worker blocks its OS
    /// thread.  [`FutexWait`] by default.
    type Wait: ParkWait;

    /// [`SearchIdle`]: how many workers may search at once.  [`GoCap`] by
    /// default.
    type Cap: SearchCap;

    /// [`ParkIdle`]: rounds that only spin, before the first yield.
    const SPIN_ROUNDS: u32 = 64;

    /// [`ParkIdle`]: rounds that then yield the base thread, before the
    /// worker parks.
    const YIELD_ROUNDS: u32 = 64;

    /// [`SpinIdle`], [`SearchIdle`]: yield the base thread once every this
    /// many rounds; 0 for never.  `SpinIdle` runs the duties then as well.
    const YIELD_INTERVAL: u32 = 64;

    /// [`SearchIdle`]: a searcher runs the duties once every this many
    /// rounds; 0 for never.
    const DUTY_INTERVAL: u32 = 4;

    /// [`SearchIdle`]: a searcher reads the clock, to see whether its time
    /// is up, once every this many rounds; 0 for never, so that it searches
    /// until it finds work.
    const CLOCK_INTERVAL: u32 = 16;

    /// [`SearchIdle`]: a worker whose idle periods average this or more
    /// parks at once instead of searching.
    const SEARCH_LIMIT: Duration = Duration::from_micros(100);

    /// [`SearchIdle`]: a searcher gives up after this many times its average
    /// idle period.
    const SEARCH_FACTOR: u32 = 2;

    /// [`SearchIdle`]: a shorter average, such as that of a worker that was
    /// never idle before, counts as this.
    const MIN_AVERAGE: Duration = Duration::from_micros(1);

    /// [`SearchIdle`]: the latest idle period enters the moving average with
    /// a weight of one over this; at least 1.
    const AVERAGE_WINDOW: u32 = 4;
}

/// The default [`IdleConfig`].
pub struct DefaultIdleConfig;

crate::impl_with_defaults! {
    impl IdleConfig for DefaultIdleConfig {}
}

/// Whether `round` is one of every `interval` rounds; never if that is 0.
#[inline(always)]
pub(crate) fn is_every(interval: u32, round: u32) -> bool {
    interval != 0 && round % interval == 0
}

// ---------------------------------------------------------------------------
// SpinIdle
// ---------------------------------------------------------------------------

/// Never sleeps: spin, and yield to the OS every
/// [`YIELD_INTERVAL`](IdleConfig::YIELD_INTERVAL) consecutive empty rounds.
/// Lowest wake latency and zero producer-side cost, at the price of burning
/// a core per idle worker.
pub struct SpinIdle<N: IdleConfig = DefaultIdleConfig> {
    _config: PhantomData<fn() -> N>,
}

impl<N: IdleConfig> Default for SpinIdle<N> {
    fn default() -> Self {
        SpinIdle { _config: PhantomData }
    }
}

impl<N: IdleConfig> IdlePolicy for SpinIdle<N> {
    type Episode = u32;

    #[inline(always)]
    fn new_work(&self) {}

    #[inline(always)]
    fn work_found<C: IdleContext>(&self, ep: &mut u32, _cx: &C) {
        *ep = 0;
    }

    #[inline(always)]
    fn no_work_found<C: IdleContext>(&self, ep: &mut u32, cx: &C) {
        std::hint::spin_loop();
        if !cx.retry() {
            *ep += 1;
            if is_every(N::YIELD_INTERVAL, *ep) {
                cx.run_duties();
                cx.yield_now();
            }
        }
    }

    #[inline(always)]
    fn shutdown<D: IdleDuties>(&self) {}
}

// ---------------------------------------------------------------------------
// ParkIdle
// ---------------------------------------------------------------------------

/// Spins, then yields, then blocks the OS thread until a producer wakes it,
/// through `N::Wait` ([`FutexWait`] by default, [`CondvarWait`]).  `N` also
/// says for how many rounds ([`IdleConfig`]).
///
/// Blocks the *OS thread*: the pool's `Base` must be a system whose threads
/// are OS threads (`OsSystem`); parking a worker that is itself a user-level
/// thread of another scheduler would stall that scheduler's worker.
///
/// Protocol (rayon's sleep protocol, reduced to one wait address):
///
/// 1. After enough empty rounds a worker *registers* (`sleepers += 1`),
///    snapshots `epoch`, and returns to the caller for one more full search.
/// 2. If that search finds nothing, the next call waits *only if `epoch`
///    is unchanged*.
/// 3. A producer, after publishing work, issues a `SeqCst` fence and reads
///    `sleepers`; if non-zero it bumps `epoch` and wakes one waiter.
///
/// Correctness is the classic store-buffering (Dekker) argument: the worker
/// does `sleepers += 1; fence; read queues`, the producer does `write queue;
/// fence; read sleepers`, so at least one of them sees the other. If the
/// producer sees the registration it bumps `epoch`, and the worker's wait
/// cannot miss it: the kernel compares `epoch` with the snapshot atomically
/// with queueing the waiter ([`FutexWait`]), or the check runs under the
/// lock the producer passes through ([`CondvarWait`]). If the worker sees the queue write, the extra
/// search finds the work. The fences are required on weak-memory hardware:
/// neither the deque push nor a `SeqCst` RMW alone orders a store before a
/// later load on another location.
pub struct ParkIdle<N: IdleConfig = DefaultIdleConfig> {
    sleepers: AtomicUsize,
    epoch: AtomicU32,
    wait: N::Wait,
    _config: PhantomData<fn() -> N>,
}

impl<N: IdleConfig> Default for ParkIdle<N> {
    fn default() -> Self {
        ParkIdle { sleepers: AtomicUsize::new(0), epoch: AtomicU32::new(0), wait: N::Wait::default(), _config: PhantomData }
    }
}

/// How a parked worker blocks its OS thread until `epoch` changes: the
/// other half of [`ParkIdle`].
pub trait ParkWait: Default + Send + Sync + 'static {
    /// Block while `epoch == seen` and `finished` is false (spurious
    /// returns allowed: the caller re-checks).
    fn wait(&self, epoch: &AtomicU32, seen: u32, finished: &AtomicBool);

    /// [`wait`](Self::wait), returning after `timeout` at the latest.
    fn wait_timeout(&self, epoch: &AtomicU32, seen: u32, finished: &AtomicBool, timeout: Duration);

    /// Called after `epoch` was bumped: wake one waiter.
    fn wake_one(&self, epoch: &AtomicU32);

    /// Called after `epoch` was bumped: wake every waiter.
    fn wake_all(&self, epoch: &AtomicU32);
}

/// Waits on `epoch`'s address in the kernel (Linux `futex`, macOS
/// `os_sync_wait_on_address`, macOS 14.4+): a wake costs one system call
/// and no lock.  Elsewhere it falls back to yielding in a loop.
#[derive(Default)]
pub struct FutexWait;

impl ParkWait for FutexWait {
    fn wait(&self, epoch: &AtomicU32, seen: u32, finished: &AtomicBool) {
        if epoch.load(Ordering::SeqCst) == seen && !finished.load(Ordering::Acquire) {
            futex::wait(epoch, seen);
        }
    }

    fn wait_timeout(&self, epoch: &AtomicU32, seen: u32, finished: &AtomicBool, timeout: Duration) {
        if epoch.load(Ordering::SeqCst) == seen && !finished.load(Ordering::Acquire) {
            futex::wait_timeout(epoch, seen, timeout);
        }
    }

    #[inline(never)]
    fn wake_one(&self, epoch: &AtomicU32) {
        futex::wake(epoch, false);
    }

    fn wake_all(&self, epoch: &AtomicU32) {
        futex::wake(epoch, true);
    }
}

/// Waits on a condition variable (one mutex for the pool): portable, but a
/// wake takes the lock and the woken thread takes it again.
#[derive(Default)]
pub struct CondvarWait {
    lock: Mutex<()>,
    cv: Condvar,
}

impl ParkWait for CondvarWait {
    fn wait(&self, epoch: &AtomicU32, seen: u32, finished: &AtomicBool) {
        let mut g = self.lock.lock().unwrap();
        while epoch.load(Ordering::SeqCst) == seen && !finished.load(Ordering::Acquire) {
            g = self.cv.wait(g).unwrap();
        }
    }

    fn wait_timeout(&self, epoch: &AtomicU32, seen: u32, finished: &AtomicBool, timeout: Duration) {
        let g = self.lock.lock().unwrap();
        if epoch.load(Ordering::SeqCst) == seen && !finished.load(Ordering::Acquire) {
            drop(self.cv.wait_timeout(g, timeout).unwrap());
        }
    }

    #[inline(never)]
    fn wake_one(&self, _epoch: &AtomicU32) {
        drop(self.lock.lock().unwrap());
        self.cv.notify_one();
    }

    fn wake_all(&self, _epoch: &AtomicU32) {
        drop(self.lock.lock().unwrap());
        self.cv.notify_all();
    }
}

/// Waits for a word to change (Linux futex, macOS `os_sync_wait_on_address`).
pub(crate) mod futex {
    use std::sync::atomic::AtomicU32;
    use std::time::Duration;

    #[cfg(target_os = "macos")]
    unsafe extern "C" {
        fn os_sync_wait_on_address(addr: *mut libc::c_void, value: u64, size: usize, flags: u32) -> i32;
        fn os_sync_wait_on_address_with_timeout(
            addr: *mut libc::c_void,
            value: u64,
            size: usize,
            flags: u32,
            clockid: u32,
            timeout_ns: u64,
        ) -> i32;
        fn os_sync_wake_by_address_any(addr: *mut libc::c_void, size: usize, flags: u32) -> i32;
        fn os_sync_wake_by_address_all(addr: *mut libc::c_void, size: usize, flags: u32) -> i32;
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn wait(a: &AtomicU32, seen: u32) {
        unsafe { os_sync_wait_on_address(a.as_ptr() as *mut _, seen as u64, 4, 0) };
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn wait_timeout(a: &AtomicU32, seen: u32, t: Duration) {
        // OS_CLOCK_MACH_ABSOLUTE_TIME
        let ns = (t.as_nanos() as u64).max(1);
        unsafe { os_sync_wait_on_address_with_timeout(a.as_ptr() as *mut _, seen as u64, 4, 0, 32, ns) };
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn wake(a: &AtomicU32, all: bool) {
        unsafe {
            if all {
                os_sync_wake_by_address_all(a.as_ptr() as *mut _, 4, 0);
            } else {
                os_sync_wake_by_address_any(a.as_ptr() as *mut _, 4, 0);
            }
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn wait(a: &AtomicU32, seen: u32) {
        unsafe {
            libc::syscall(
                libc::SYS_futex,
                a.as_ptr(),
                libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
                seen,
                std::ptr::null::<libc::timespec>(),
            )
        };
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn wait_timeout(a: &AtomicU32, seen: u32, t: Duration) {
        let ts = libc::timespec { tv_sec: t.as_secs() as libc::time_t, tv_nsec: t.subsec_nanos() as libc::c_long };
        unsafe {
            libc::syscall(libc::SYS_futex, a.as_ptr(), libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG, seen, &ts as *const libc::timespec)
        };
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn wake(a: &AtomicU32, all: bool) {
        let n = if all { i32::MAX } else { 1 };
        unsafe { libc::syscall(libc::SYS_futex, a.as_ptr(), libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG, n) };
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    pub(crate) fn wait(_a: &AtomicU32, _seen: u32) {
        std::thread::yield_now();
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    pub(crate) fn wait_timeout(_a: &AtomicU32, _seen: u32, _t: Duration) {
        std::thread::yield_now();
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    pub(crate) fn wake(_a: &AtomicU32, _all: bool) {}
}

#[derive(Default)]
pub struct ParkEpisode {
    rounds: u32,
    /// `Some(epoch snapshot)` iff this worker is registered in `sleepers`.
    ticket: Option<u32>,
    /// This worker keeps the duties' due times while parked
    /// (`DutyRegistry::park_timeout`).
    timed: bool,
}

impl<N: IdleConfig> ParkIdle<N> {
    #[inline(never)]
    fn wake_one(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        self.wait.wake_one(&self.epoch);
    }

    fn unregister(&self, ep: &mut ParkEpisode) {
        if ep.ticket.take().is_some() {
            self.sleepers.fetch_sub(1, Ordering::SeqCst);
        }
        ep.rounds = 0;
    }
}

impl<N: IdleConfig> IdlePolicy for ParkIdle<N> {
    type Episode = ParkEpisode;

    #[inline]
    fn new_work(&self) {
        fence(Ordering::SeqCst);
        if self.sleepers.load(Ordering::Relaxed) != 0 {
            self.wake_one();
        }
    }

    #[inline]
    fn work_found<C: IdleContext>(&self, ep: &mut ParkEpisode, cx: &C) {
        if ep.ticket.is_some() || ep.rounds != 0 || ep.timed {
            self.unregister(ep);
            if ep.timed {
                cx.duty_idle_done(&mut ep.timed);
            }
        }
    }

    fn no_work_found<C: IdleContext>(&self, ep: &mut ParkEpisode, cx: &C) {
        if cx.retry() {
            std::hint::spin_loop();
            return;
        }
        match ep.ticket {
            None => {
                ep.rounds += 1;
                if ep.rounds <= N::SPIN_ROUNDS {
                    std::hint::spin_loop();
                } else if ep.rounds <= N::SPIN_ROUNDS + N::YIELD_ROUNDS {
                    cx.run_duties();
                    cx.yield_now();
                } else {
                    // Last chance before sleeping: once per park, which
                    // costs a system call anyway.
                    cx.run_duties();
                    self.sleepers.fetch_add(1, Ordering::SeqCst);
                    fence(Ordering::SeqCst);
                    ep.ticket = Some(self.epoch.load(Ordering::SeqCst));
                }
            }
            Some(seen) => {
                // The one worker that keeps the duties' deadlines while
                // asleep wakes at the earliest (see `DutyRegistry::park_timeout`).
                cx.parking();
                match cx.duty_park_timeout(&mut ep.timed) {
                    Some(t) => self.wait.wait_timeout(&self.epoch, seen, cx.finished(), t),
                    None => self.wait.wait(&self.epoch, seen, cx.finished()),
                }
                cx.woke();
                self.unregister(ep);
            }
        }
    }

    fn shutdown<D: IdleDuties>(&self) {
        fence(Ordering::SeqCst);
        self.epoch.fetch_add(1, Ordering::SeqCst);
        self.wait.wake_all(&self.epoch);
        D::release_timed();
    }
}

// ---------------------------------------------------------------------------
// SearchIdle
// ---------------------------------------------------------------------------

/// How many idle workers may search (spin) at once, given the pool size,
/// how many are parked and how many search already.
pub trait SearchCap: Default + Send + Sync + 'static {
    fn cap(workers: usize, parked: usize, searching: usize) -> usize;
}

/// Half the busy workers, at least one (Go's scheduler): few searchers
/// when parallelism is low.  The default.
#[derive(Default)]
pub struct GoCap;

impl SearchCap for GoCap {
    #[inline]
    fn cap(workers: usize, parked: usize, searching: usize) -> usize {
        (workers.saturating_sub(parked + searching) / 2).max(1)
    }
}

/// Half the workers, at least one (Tokio's multi-threaded runtime): work
/// is picked up sooner when parallelism is low, at more energy.
#[derive(Default)]
pub struct HalfCap;

impl SearchCap for HalfCap {
    #[inline]
    fn cap(workers: usize, _parked: usize, _searching: usize) -> usize {
        (workers / 2).max(1)
    }
}

/// At most `N` searchers.
#[derive(Default)]
pub struct FixedCap<const N: usize>;

impl<const N: usize> SearchCap for FixedCap<N> {
    #[inline]
    fn cap(_workers: usize, _parked: usize, _searching: usize) -> usize {
        N
    }
}

/// The standard parking idle policy: a few idle workers search, the others
/// park ([`ParkIdle`]'s protocol, on a futex).
///
/// * At most [`N::Cap`](IdleConfig::Cap) workers search at once (Go and
///   Tokio limit their spinning threads the same way); a worker over the cap
///   parks at once.
/// * A searcher spins for a multiple
///   ([`SEARCH_FACTOR`](IdleConfig::SEARCH_FACTOR)) of the average length of
///   its own past idle periods if that average is below
///   [`SEARCH_LIMIT`](IdleConfig::SEARCH_LIMIT), else it parks at once.  The
///   clock is read on the idle worker itself, every
///   [`CLOCK_INTERVAL`](IdleConfig::CLOCK_INTERVAL) rounds; no OS timer.
/// * A producer wakes a sleeper only when nobody searches; a searcher that
///   finds work and was the last one wakes one sleeper, so that while work
///   is around someone keeps looking and parallelism ramps up one worker at
///   a time (Go's `wakep`, Tokio's `transition_worker_from_searching`).
/// * A worker kept awake by a poll hook searches as well and never times
///   out; it counts as a searcher when the cap allows.
///
/// Lost wakeups: a producer that skips the wake because a worker searches
/// published its work before its fence; a searcher that stops decrements
/// `searching` and registers as a sleeper before its fence, then searches
/// once more ([`ParkIdle`]'s protocol), so either the producer sees no
/// searcher (and then the registration, or the searcher sees the work) or
/// the searcher's last search sees the work.  A worker over the cap
/// increments `searching` only briefly and goes the same way.
pub struct SearchIdle<N: IdleConfig = DefaultIdleConfig> {
    park: ParkIdle<N>,
    searching: AtomicUsize,
    workers: AtomicUsize,
}

impl<N: IdleConfig> Default for SearchIdle<N> {
    fn default() -> Self {
        SearchIdle {
            park: ParkIdle::default(),
            searching: AtomicUsize::new(0),
            workers: AtomicUsize::new(1),
        }
    }
}

#[derive(Default)]
pub struct SearchEpisode {
    park: ParkEpisode,
    /// `Some(start)` while this worker counts in `searching`.
    search_since: Option<Instant>,
    /// This episode decided to park.
    parking: bool,
    /// Start of this idle period, and the moving average of past periods.
    since: Option<Instant>,
    avg_ns: u64,
    spin_ns: u64,
}

impl<N: IdleConfig> SearchIdle<N> {
    /// Become a searcher if the cap allows; `now` starts the spin.
    fn try_search(&self, ep: &mut SearchEpisode, now: Instant) -> bool {
        let n = self.searching.fetch_add(1, Ordering::SeqCst);
        let parked = self.park.sleepers.load(Ordering::Relaxed);
        if n < <N::Cap as SearchCap>::cap(self.workers.load(Ordering::Relaxed), parked, n) {
            ep.search_since = Some(now);
            ep.park.rounds = 0;
            true
        } else {
            self.searching.fetch_sub(1, Ordering::SeqCst);
            false
        }
    }

    /// How long a worker whose idle periods average `avg_ns` searches.
    #[inline]
    fn search_ns(avg_ns: u64) -> u64 {
        if avg_ns < N::SEARCH_LIMIT.as_nanos() as u64 {
            N::SEARCH_FACTOR as u64 * avg_ns.max(N::MIN_AVERAGE.as_nanos() as u64)
        } else {
            0
        }
    }

    /// Stop searching; whether this was the last searcher.
    fn stop_searching(&self, ep: &mut SearchEpisode) -> bool {
        if ep.search_since.take().is_some() {
            self.searching.fetch_sub(1, Ordering::SeqCst) == 1
        } else {
            false
        }
    }

    fn start_parking(&self, ep: &mut SearchEpisode) {
        ep.parking = true;
        // Straight to registration in `ParkIdle`'s protocol.
        ep.park.rounds = N::SPIN_ROUNDS + N::YIELD_ROUNDS;
    }
}

impl<N: IdleConfig> IdlePolicy for SearchIdle<N> {
    type Episode = SearchEpisode;

    fn set_workers(&self, n: usize) {
        self.workers.store(n, Ordering::Relaxed);
    }

    #[inline]
    fn new_work(&self) {
        fence(Ordering::SeqCst);
        if self.searching.load(Ordering::Relaxed) == 0 && self.park.sleepers.load(Ordering::Relaxed) != 0 {
            self.park.wake_one();
        }
    }

    #[inline]
    fn work_found<X: IdleContext>(&self, ep: &mut SearchEpisode, cx: &X) {
        if let Some(t) = ep.since.take() {
            let d = t.elapsed().as_nanos() as u64;
            let window = N::AVERAGE_WINDOW as u64;
            ep.avg_ns = ep.avg_ns - ep.avg_ns / window + d / window;
        }
        let last = self.stop_searching(ep);
        ep.parking = false;
        self.park.work_found(&mut ep.park, cx);
        if last {
            fence(Ordering::SeqCst);
            if self.park.sleepers.load(Ordering::Relaxed) != 0 {
                self.park.wake_one();
            }
        }
    }

    fn no_work_found<X: IdleContext>(&self, ep: &mut SearchEpisode, cx: &X) {
        if cx.retry() {
            // Work nearby, or a poll hook waiting: stay awake, as a searcher
            // if the cap allows.
            if ep.search_since.is_none() && !ep.parking {
                self.try_search(ep, Instant::now());
            }
            std::hint::spin_loop();
            return;
        }
        if !ep.parking {
            match ep.search_since {
                None => {
                    let now = Instant::now();
                    if ep.since.is_none() {
                        ep.since = Some(now);
                    }
                    ep.spin_ns = Self::search_ns(ep.avg_ns).max(cx.duty_wait_spin_ns());
                    if self.try_search(ep, now) {
                        return;
                    }
                    self.start_parking(ep);
                }
                Some(since) => {
                    ep.park.rounds += 1;
                    if !is_every(N::CLOCK_INTERVAL, ep.park.rounds) || (since.elapsed().as_nanos() as u64) < ep.spin_ns {
                        if is_every(N::DUTY_INTERVAL, ep.park.rounds) {
                            // A searcher runs the duties often: one may
                            // complete what a suspended task waits for.
                            cx.run_duties();
                        }
                        if is_every(N::YIELD_INTERVAL, ep.park.rounds) {
                            cx.yield_now();
                        } else {
                            std::hint::spin_loop();
                        }
                        return;
                    }
                    self.stop_searching(ep);
                    self.start_parking(ep);
                }
            }
        }
        self.park.no_work_found(&mut ep.park, &NoRetry(cx));
        if ep.park.ticket.is_none() && ep.park.rounds == 0 {
            // Woken from the park: start over if nothing turns up.
            ep.parking = false;
        }
    }

    fn shutdown<D: IdleDuties>(&self) {
        self.park.shutdown::<D>();
    }
}
